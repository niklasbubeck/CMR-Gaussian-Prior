"""Why does photometric guidance hurt? Sweep its scale, schedule and form on one run (held-out SAX protocol:
every2 hold-out, PSNR over the sampling region, one sample per subject, the same noise for every
setting). The gradient channels stay on in every setting (the model needs them); only the extra update changes.

  z        the run's step, z_{t+dt} = z_t + dt v - lam * grad R_Seen(z_t), applied for t >= t0 only
  zdt      the same with dt * lam (the step scales with the Euler step: same total push for any step count)
  x        the gradient at the clean estimate x1 = z + (1 - t) v, corrected before the step: x1 -= lam * grad R_Seen(x1)
  xo       the official release (free_range_gs/model.py): z_{t+dt} = z_t + dt v - lam * grad R_Seen(x1),
           x1 = z_t + (1 - t) v; gradient at the clean estimate, applied to z with no dt and no 1/(1-t)
  post     no guidance during sampling; afterwards n_post plain gradient steps on R_Seen at the final sample

Per setting: psnr (conditioning slices), psnr_holdout, psnr_la, and the size of the guidance step relative to the
Euler step (|lam g| / |dt v|, mean over the guided steps).

    python scripts/eval/guidance_schedule.py --run runs/lrz_ckpt/h1_latest --subjects 16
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

KEYS = ('psnr', 'psnr_holdout', 'psnr_holdout_linear', 'psnr_la')


def settings(lam0: float, n0: int) -> list[dict]:
    """(name, mode, lam, t0, steps, n_post)."""
    S = []
    add = lambda mode, lam, t0=0.0, steps=n0, n_post=0: S.append(dict(mode=mode, lam=lam, t0=t0, steps=steps,
                                                                       n_post=n_post))
    add('z', 0.0)
    for lam in (0.5, 1, 2, 5, 10, 20, lam0, 100):                 # scale, every step (the run's form)
        add('z', float(lam))
    for t0 in (0.5, 0.8, 0.9):                                     # schedule: late steps only
        for lam in (5, 20, lam0):
            add('z', float(lam), t0)
    for steps in (100, 200):                                       # finer steps, same total push (lam * steps)
        for lam in (5, lam0):
            add('zdt', float(lam) * n0, 0.0, steps)
    add('z', 0.0, 0.0, 200)
    for lam in (1, 5, 20, 100):                                    # gradient at the clean estimate
        add('x', float(lam))
        add('x', float(lam), 0.8)
    for lam in (1, 5, 20, lam0, 100):                              # the official update (released code)
        add('xo', float(lam))
    for lam in (5, 20, lam0):
        add('xo', float(lam), 0.8)
    for n_post in (10, 50):                                        # test-time fit of the seen slices only
        for lam in (5, lam0):
            add('post', float(lam), 1.0, n0, n_post)
    for n_post in (1, 3, 20, 100, 200):                            # its strength: prior -> fit of the seen slices
        add('post', 5.0, 1.0, n0, n_post)
    for s in S:
        s['name'] = (f"{s['mode']}_lam{s['lam']:g}_t{s['t0']:g}_n{s['steps']}"
                     + (f"_post{s['n_post']}" if s['n_post'] else ''))
    return S


@torch.no_grad()
def sample(run, ds, e, kept, dev, gfn, seed: int, s: dict, cfg):
    """One sample with setting s: physical parameters (K, C) and the mean guidance / Euler step-size ratio."""
    ki = torch.as_tensor(kept)
    sl, geo, reg = ds._resize(e['slices'][ki], e['geometry'][ki], e['region'][ki])
    gd = gfn({'slices': sl, 'geometry': geo, 'region': reg, 'mask': torch.ones(len(ki), dtype=torch.bool)})
    g = torch.Generator(device=dev).manual_seed(int(seed))
    den, n = run['den'], s['steps']
    dt, ratios = 1.0 / n, []

    def grad_at(x):
        with torch.autocast('cuda', enabled=False), torch.enable_grad():
            return gd.renderer.batch_grad(x.float(), normaliser=gd.normaliser)

    with torch.autocast('cuda', torch.bfloat16):
        tok = run['cond'](sl[None].to(dev), geo[None].to(dev), None)
        z = torch.randn((1, cfg.n_gaussians, cfg.c_gaussian), device=dev, generator=g)
        for i in range(n):
            t = i * dt
            tt = torch.full((1,), t, device=dev)
            out, gz = gd.predict(den, z, tt, tok)
            v = model_to_velocity(out, z, tt, getattr(cfg, 'prediction', 'x')).float()
            on = s['lam'] > 0 and t >= s['t0'] - 1e-9
            if on and s['mode'] == 'x':                            # clean estimate x1 = z + (1 - t) v, corrected
                x1 = z.float() + (1 - t) * v
                dv = s['lam'] * grad_at(x1) / max(1 - t, dt)
                v = v - dv
            if on and s['mode'] == 'xo':                           # gradient at x1 from the unguided v
                gx = grad_at(z.float() + (1 - t) * v)
            step = dt * v
            z = z + step
            if on and s['mode'] == 'xo':
                ratios.append(float((s['lam'] * gx).norm() / (step.norm() + 1e-12)))
                z = z - s['lam'] * gx
            if on and s['mode'] == 'x':
                ratios.append(float(dt * dv.norm() / (step.norm() + 1e-12)))
            if on and s['mode'] in ('z', 'zdt'):
                lam = s['lam'] * (dt if s['mode'] == 'zdt' else 1.0)
                ratios.append(float((lam * gz).norm() / (step.norm() + 1e-12)))
                z = z - lam * gz
        z = z.float()
        for _ in range(s['n_post']):
            z = z - s['lam'] * grad_at(z)                         # the run's step size, n_post times
    z = z[0].cpu()
    return (z * run['stats'][1] + run['stats'][0]).numpy(), (float(np.mean(ratios)) if ratios else 0.0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    p.add_argument('--split', default='val')
    p.add_argument('--subjects', type=int, default=16)
    p.add_argument('--holdout', default='every2')
    p.add_argument('--la-views', default='2ch,3ch,4ch')
    p.add_argument('--only', nargs='*', default=None, help='setting names to run (default all)')
    p.add_argument('--out', default=None)
    a = p.parse_args()
    dev = torch.device('cuda')
    torch.backends.cuda.matmul.allow_tf32 = True
    run = load_run(Path(a.run), dev)
    cfg = run['cfg']
    if not cfg.concat_render_grad:
        raise SystemExit('run has no photometric gradient channels')
    lam0, n0 = float(cfg.lambda_pg) or 50.0, int(cfg.n_sampling_steps)
    S = [s for s in settings(lam0, n0) if a.only is None or s['name'] in a.only]
    ds = WorldGaussianDataset(cfg.world_gaussians, cfg.world_images, a.split, image_size=cfg.image_size,
                              stats=run['stats'], semantic_lmdb=cfg.semantic_lmdb,
                              semantic_dims=int(cfg.semantic_dims or 0))
    sr.set_layout('chol', ds.length_scale_mm, ds.min_scale_mm, ds.max_scale_mm, additive=ds.additive)
    sr.set_psf(bool(getattr(cfg, 'render_psf', False)), 8.0, ds.length_scale_mm)
    sr.set_render_method(getattr(cfg, 'render_method', ds.render_method))
    hold = Holdout(a.holdout)
    picked = [s for s in ds.ids if hold.held(ds.conditioning(s)['n_slices'])][:a.subjects]
    out = Path(a.out or Path(a.run) / f'guidance_schedule_{a.split}')
    out.mkdir(parents=True, exist_ok=True)
    print(f"{run['name']}@{run['step']}: {len(picked)} {a.split} subjects, {hold.spec}, {n0} Euler steps, "
          f"run lambda_pg {cfg.lambda_pg}, {len(S)} settings", flush=True)
    gfn = guidance_fn(run, dev)
    rows = []
    for i, sid in enumerate(picked):
        t0 = time.time()
        ws = WorldSubject(ds, sid, dev, hold.value, ('psnr',), parse_la_views(a.la_views))
        e = ds.conditioning(sid)
        row = {'subject': sid}
        for s in S:
            ts = time.time()
            gen, ratio = sample(run, ds, e, ws.kept, dev, gfn, 0, s, cfg)
            r = ws.evaluate(ws.render_of(gen))
            row.update({f"{s['name']}/{k}": r[k] for k in KEYS if k in r})
            row[f"{s['name']}/ratio"], row[f"{s['name']}/sec"] = ratio, time.time() - ts
        row['target/psnr_holdout'] = ws.evaluate(ws.target())['psnr_holdout']
        rows.append(row)
        base = S[0]['name']
        print(f"  [{i + 1}/{len(picked)}] {sid} {time.time() - t0:.0f} s  lam0 {row[f'{base}/psnr']:.2f}/"
              f"{row[f'{base}/psnr_holdout']:.2f} (seen/held)", flush=True)
        (out / 'rows.json').write_text(json.dumps(rows, indent=1))
        del ws

    agg = {k: float(np.nanmean([r[k] for r in rows if k in r])) for k in rows[0] if k != 'subject'}
    lin = agg[f"{S[0]['name']}/psnr_holdout_linear"]
    lines = [f"# guidance schedule: {run['name']} @ step {run['step']}, {len(rows)} {a.split} subjects, {hold.spec}",
             '', f"linear interpolation held-out {lin:.2f} dB, target fit held-out {agg['target/psnr_holdout']:.2f} dB",
             '', '| mode | lambda | t0 | Euler steps | post steps | seen PSNR | held-out PSNR | LA PSNR '
             '| guidance / Euler step | s per sample |', '|---|---|---|---|---|---|---|---|---|---|']
    for s in S:
        n = s['name']
        lines.append(f"| {s['mode']} | {s['lam']:g} | {s['t0']:g} | {s['steps']} | {s['n_post']} | "
                     f"{agg[f'{n}/psnr']:.2f} | {agg[f'{n}/psnr_holdout']:.2f} | "
                     f"{agg.get(f'{n}/psnr_la', float('nan')):.2f} | {agg[f'{n}/ratio']:.3g} | "
                     f"{agg[f'{n}/sec']:.1f} |")
    (out / 'summary.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
