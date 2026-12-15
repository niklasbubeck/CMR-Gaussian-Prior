"""Sampling ablation of one trained world-space prior on held-out SAX slices (cardiac_eval conventions, the probe's
protocol: every2 hold-out, PSNR over the sampling region; photometric guidance step off, lambda_pg = 0):

  steps     Euler with N in --steps-list, noise temperature 1                     (--seeds seeds each)
  heun      Heun (2nd order; the last step Euler, as x-prediction's v = (x - z) / (1 - t) is singular at t = 1),
            N in --heun-list
  temp      Euler 50 steps from tau * eps, tau in --temps (tau = 0: one deterministic sample)
  mean      Euler 50 steps, --mean-seeds samples: the pixel-wise mean render of the first M (the MMSE estimate;
            single-sample MSE = bias^2 + V, mean-of-M MSE = bias^2 + V / M)
  refine    test-time fit of the Gaussians to the conditioning slices only (Adam on the normalised parameters,
            L1 over the region as in R_Seen), from the prior's sample (seed 0, Euler 50) and from noise
            (a fit from scratch with the same budget); scored after each of --refine-iters

Per subject the rows go to <out>/rows_<shard>.json; --aggregate <out> merges the shards into summary.md / .json
(mean over subjects of the region-pooled PSNR; +- the std over seeds of the subject-mean, where there are seeds).

    python scripts/eval/sampling_ablation.py --run runs/lrz_snap/e1 --subjects 32 --shard 0 --nshards 8 --out ...
    python scripts/eval/sampling_ablation.py --aggregate <out>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from heldout_world import guidance_fn, load_run  # noqa: E402

from cardiac_eval.holdout import Holdout  # noqa: E402
from cardiac_eval.sax import parse_la_views  # noqa: E402
from gaussgen.generative_prior.cardiac import slice_render as sr  # noqa: E402
from gaussgen.generative_prior.cardiac.data_world import WorldGaussianDataset  # noqa: E402
from gaussgen.generative_prior.cardiac.probe_world import WorldSubject  # noqa: E402
from gaussgen.generative_prior.flow.matching import model_to_velocity  # noqa: E402

KEYS = ('psnr', 'psnr_holdout', 'psnr_la')


def mean_render(renders):
    """The pixel-wise mean of render callbacks."""
    def render(p, frames):
        return torch.stack([r(p, frames) for r in renders]).mean(0)
    return render


class Sampler:
    """The prior's flow for one subject: tokens and the gradient-channel renderer built once, integrated with
    Euler or Heun from tau * eps (lambda_pg = 0: the gradient channels only, no extra Euler term)."""

    def __init__(self, run, ds, e, kept, dev, gfn):
        self.run, self.dev = run, dev
        ki = torch.as_tensor(kept)
        sl, geo, reg = ds._resize(e['slices'][ki], e['geometry'][ki], e['region'][ki])
        sample = {'slices': sl, 'geometry': geo, 'region': reg, 'mask': torch.ones(len(ki), dtype=torch.bool)}
        self.gd = gfn(sample) if gfn is not None else None
        cfg = run['cfg']
        self.shape = (1, cfg.n_gaussians, cfg.c_gaussian)
        with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
            self.tok = run['cond'](sl[None].to(dev), geo[None].to(dev), None)

    def velocity(self, z, t):
        tt = torch.full((1,), float(t), device=self.dev)
        with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
            out = (self.gd.predict(self.run['den'], z, tt, self.tok)[0] if self.gd is not None
                   else self.run['den'](z, tt, self.tok)).float()
        return model_to_velocity(out, z, tt, getattr(self.run['cfg'], 'prediction', 'x'))

    def sample(self, n, solver='euler', tau=1.0, seed=0):
        """(1, K, C) normalised sample and the number of network evaluations."""
        g = torch.Generator(device=self.dev).manual_seed(int(seed))
        z = tau * torch.randn(self.shape, device=self.dev, generator=g)
        dt, nfe = 1.0 / max(n, 1), 0                                         # n = 0: the noise itself, no network evaluation
        for i in range(n):
            t = i * dt
            v = self.velocity(z, t)
            nfe += 1
            if solver == 'heun' and i < n - 1:
                ze = z + dt * v
                v2 = self.velocity(ze, t + dt)
                nfe += 1
                z = z + dt * 0.5 * (v + v2)
            else:
                z = z + dt * v
        return z, nfe

    def physical(self, z):
        mean, std = self.run['stats']
        return (z[0].float().cpu() * std + mean).numpy()


def refine(z0, run, ds, e, kept, dev, iters, lr):
    """Adam on the normalised parameters against the conditioning slices (at the training image size, as R_Seen;
    region L1); the physical
    parameters after each iteration count in `iters`."""
    mean, std = (s.to(dev) for s in run['stats'])
    ki = torch.as_tensor(kept)
    sl, geo, reg = ds._resize(e['slices'][ki], e['geometry'][ki], e['region'][ki])
    sl, geo, reg = sl.to(dev), geo.to(dev), reg.to(dev)
    z = z0.detach()[0].float().clone().requires_grad_(True)
    opt = torch.optim.Adam([z], lr=lr)
    out, losses = {}, {}
    for it in range(max(iters) + 1):
        if it in iters:
            out[it] = (z.detach() * std + mean).cpu().numpy()
        if it == max(iters):
            break
        loss = sr.slice_l1(z * std + mean, geo, sl, region=reg)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if it + 1 in iters:
            losses[it + 1] = float(loss.detach())
    return out, losses


def run_shard(a):
    dev = torch.device('cuda')
    run = load_run(Path(a.run), dev)
    cfg = run['cfg']
    cfg.lambda_pg = 0.0
    ds = WorldGaussianDataset(cfg.world_gaussians, cfg.world_images, a.split, image_size=cfg.image_size,
                              stats=run['stats'], semantic_lmdb=cfg.semantic_lmdb,
                              semantic_dims=int(cfg.semantic_dims or 0))
    sr.set_layout('chol', ds.length_scale_mm, ds.min_scale_mm, ds.max_scale_mm, additive=ds.additive)
    sr.set_psf(bool(getattr(cfg, 'render_psf', False)), 8.0, ds.length_scale_mm)
    sr.set_render_method(getattr(cfg, 'render_method', ds.render_method))
    hold = Holdout(a.holdout)
    picked = [s for s in ds.ids if hold.held(ds.conditioning(s)['n_slices'])][:a.subjects]
    mine = picked[a.shard::a.nshards]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gfn = guidance_fn(run, dev)
    seeds = list(range(a.seeds))
    iters = sorted(int(x) for x in a.refine_iters.split(','))
    print(f"{run['name']}@{run['step']}: shard {a.shard}/{a.nshards}, {len(mine)} of {len(picked)} {a.split} "
          f"subjects, {hold.spec}, lambda_pg 0", flush=True)
    rows = []
    for i, sid in enumerate(mine):
        t0 = time.time()
        ws = WorldSubject(ds, sid, dev, hold.value, ('psnr',), parse_la_views(a.la_views))
        e = ds.conditioning(sid)
        smp = Sampler(run, ds, e, ws.kept, dev, gfn)
        row = {'subject': sid, 'cells': {}}

        def score(key, render, **extra):
            r = ws.evaluate(render)
            row['cells'][key] = {**{k: r[k] for k in KEYS if k in r}, **extra}
            if 'psnr_holdout_linear' in r:
                row['linear'] = r['psnr_holdout_linear']

        def timed_sample(n, solver='euler', tau=1.0, seed=0):
            torch.cuda.synchronize(); ts = time.time()
            z, nfe = smp.sample(n, solver, tau, seed)
            torch.cuda.synchronize()
            return z, nfe, time.time() - ts

        euler50 = {}
        for n in [int(x) for x in a.steps_list.split(',')]:
            for s in seeds:
                z, nfe, dt = timed_sample(n, seed=s)
                if n == 50:
                    euler50[s] = z
                score(f'steps/{n}/s{s}', ws.render_of(smp.physical(z)), nfe=nfe, seconds=dt)
        for n in [int(x) for x in a.heun_list.split(',')]:
            for s in seeds:
                z, nfe, dt = timed_sample(n, 'heun', seed=s)
                score(f'heun/{n}/s{s}', ws.render_of(smp.physical(z)), nfe=nfe, seconds=dt)
        for tau in [float(x) for x in a.temps.split(',')]:
            for s in (seeds[:1] if tau == 0 else seeds):
                z, nfe, dt = timed_sample(50, tau=tau, seed=s)
                score(f'temp/{tau:g}/s{s}', ws.render_of(smp.physical(z)), nfe=nfe, seconds=dt)
        renders = []
        for s in range(a.mean_seeds):
            z = euler50[s] if s in euler50 else smp.sample(50, seed=s)[0]
            euler50.setdefault(s, z)
            renders.append(ws.render_of(smp.physical(z)))
            if s not in seeds:
                score(f'single/s{s}', renders[-1])
        for m in [int(x) for x in a.mean_list.split(',') if int(x) <= a.mean_seeds]:
            if m > 1:
                score(f'mean/{m}', mean_render(renders[:m]))
        g = torch.Generator(device=dev).manual_seed(12345)
        starts = {'prior': euler50[0], 'noise': torch.randn(smp.shape, device=dev, generator=g)}
        for name, z0 in starts.items():
            torch.cuda.synchronize(); ts = time.time()
            ps, losses = refine(z0, run, ds, e, ws.kept, dev, iters, a.refine_lr)
            torch.cuda.synchronize()
            for it, p in ps.items():
                score(f'refine/{name}/{it}', ws.render_of(p), loss=losses.get(it), seconds=time.time() - ts)
        row['target'] = ws.evaluate(ws.target())['psnr_holdout']
        rows.append(row)
        c = row['cells']
        print(f"  [{i + 1}/{len(mine)}] {sid} {time.time() - t0:.0f} s  euler50 {c['steps/50/s0']['psnr_holdout']:.2f}"
              f"  heun10 {c['heun/10/s0']['psnr_holdout']:.2f}  tau0 {c['temp/0/s0']['psnr_holdout']:.2f}"
              f"  mean{a.mean_seeds} {c[f'mean/{a.mean_seeds}']['psnr_holdout']:.2f}"
              f"  refine prior/noise {c[f'refine/prior/{iters[-1]}']['psnr_holdout']:.2f}/"
              f"{c[f'refine/noise/{iters[-1]}']['psnr_holdout']:.2f}  linear {row['linear']:.2f}  (held-out)",
              flush=True)
        (out / f'rows_{a.shard}.json').write_text(json.dumps(rows, indent=1))
        del ws, smp
    (out / f'meta_{a.shard}.json').write_text(json.dumps({'run': run['name'], 'step': run['step'],
                                                          'args': vars(a)}, indent=1))


def mse(p):
    return 10.0 ** (-np.asarray(p, float) / 10.0)


def aggregate(d: Path):
    rows = [r for f in sorted(d.glob('rows_*.json')) for r in json.loads(f.read_text())]
    meta = json.loads(next(d.glob('meta_*.json')).read_text())
    groups = {}                                       # setting -> seed -> [per-subject cell]
    for r in rows:
        for key, cell in r['cells'].items():
            head, last = key.rsplit('/', 1)
            setting, seed = (head, last) if last[:1] == 's' and last[1:].isdigit() else (key, 's0')
            groups.setdefault(setting, {}).setdefault(seed, []).append(cell)
    res = {}
    for setting, by_seed in groups.items():
        ent = {}
        for k in KEYS + ('nfe', 'seconds', 'loss'):
            per_seed = [np.mean([c[k] for c in cells]) for cells in by_seed.values()
                        if all(c.get(k) is not None for c in cells)]
            if per_seed:
                ent[k] = float(np.mean(per_seed))
                if k in KEYS and len(per_seed) > 1:
                    ent[k + '_std'] = float(np.std(per_seed, ddof=1))
                if k in KEYS:
                    ent[k + '_mse'] = float(np.mean([mse([c[k] for c in cells]).mean() for cells in by_seed.values()]))
        ent['n_subjects'] = len(next(iter(by_seed.values())))
        ent['n_seeds'] = len(by_seed)
        res[setting] = ent
    # single-sample reference of the mean rows: every Euler-50 sample (steps/50 seeds + the extra singles)
    singles = [c for s in ('steps/50', 'single') for cells in groups.get(s, {}).values() for c in cells]
    lin = float(np.mean([r['linear'] for r in rows]))
    tgt = float(np.mean([r['target'] for r in rows]))
    summary = {'run': meta['run'], 'step': meta['step'], 'subjects': len(rows), 'linear': lin, 'target': tgt,
               'settings': res}
    if singles:
        summary['single_mse'] = {k: float(np.mean(mse([c[k] for c in singles]))) for k in KEYS
                                 if all(k in c for c in singles)}
    (d / 'summary.json').write_text(json.dumps(summary, indent=1))

    def fmt(ent, k):
        if k not in ent:
            return ''
        return f"{ent[k]:.2f}" + (f" ± {ent[k + '_std']:.2f}" if k + '_std' in ent else '')
    lines = [f"# sampling ablation: {meta['run']} @ {meta['step']}, {len(rows)} subjects, lambda_pg 0", '',
             f'linear interpolation (held-out) {lin:.2f}; target fit (held-out) {tgt:.2f}', '',
             '| setting | NFE | s / sample | conditioning | held-out | LA |', '|---|---|---|---|---|---|']
    for setting, ent in res.items():
        nfe = f"{ent['nfe']:.0f}" if 'nfe' in ent else ''
        sec = f"{ent['seconds']:.1f}" if 'seconds' in ent else ''
        lines.append(f"| {setting} | {nfe} | {sec} | {fmt(ent, 'psnr')} | {fmt(ent, 'psnr_holdout')} | "
                     f"{fmt(ent, 'psnr_la')} |")
    txt = '\n'.join(lines)
    print(txt)
    (d / 'summary.md').write_text(txt + '\n')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', help='a training run folder with checkpoint.pt')
    p.add_argument('--split', default='val')
    p.add_argument('--subjects', type=int, default=32)
    p.add_argument('--holdout', default='every2')
    p.add_argument('--seeds', type=int, default=4)
    p.add_argument('--steps-list', default='5,10,25,50,100')
    p.add_argument('--heun-list', default='5,10,25')
    p.add_argument('--temps', default='0,0.5,0.7,0.85')
    p.add_argument('--mean-seeds', type=int, default=16)
    p.add_argument('--mean-list', default='1,2,4,8,16')
    p.add_argument('--refine-iters', default='0,50,200,1000')
    p.add_argument('--refine-lr', type=float, default=5e-3)
    p.add_argument('--la-views', default='2ch,3ch,4ch')
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--nshards', type=int, default=1)
    p.add_argument('--out', default=None)
    p.add_argument('--aggregate', default=None, help='only merge the shards of this folder')
    a = p.parse_args()
    if a.aggregate:
        return aggregate(Path(a.aggregate))
    run_shard(a)


if __name__ == '__main__':
    main()
