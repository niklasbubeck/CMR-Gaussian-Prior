"""Photometric guidance at the clean estimate, swept densely over the scale and over schedules of the scale along the
sampling path: z <- z + dt v - lambda w(t) grad R_Seen(x1_hat), x1_hat = z + (1 - t) v (the 'xo' update of
guidance_schedule.py; the guidance step is not multiplied by dt). Fixed number of Euler steps (--steps, default 100).

Schedules w(t): const (1), const_clip (1, the guidance step clipped to the length of the Euler step), ramp1 / ramp2 / ramp5 (min(1, t / 0.9)^p; ramp5 is the weight of the rendering loss in
training), late50 / late80 (on for t >= 0.5 / 0.8). Per subject and setting one sample (same noise for every setting);
PSNR / SSIM / LPIPS on the input slices, the withheld slices and the long-axis views. With --fid also the Inception
features of the withheld slices and the long-axis views per setting (feats_<subject>.npz, with the subject's acquired
references); --aggregate then pools them over the subjects into FID per setting (fid_holdout, fid_la), as the paper.

    python scripts/eval/guidance_sweep_clean.py --run runs/lrz_ckpt/h2 --out runs/presentation_eval/guidance_sweep [--start 0 --n 16]
    python scripts/eval/guidance_sweep_clean.py --run runs/lrz_ckpt/h2 --out runs/presentation_eval/guidance_sweep --aggregate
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
from guidance_schedule import model_to_velocity  # noqa: E402
from heldout_world import guidance_fn, load_run  # noqa: E402

from cardiac_eval import metrics as ce  # noqa: E402
from cardiac_eval.sax import parse_la_views  # noqa: E402
from gaussgen.generative_prior.cardiac import slice_render as sr  # noqa: E402
from gaussgen.generative_prior.cardiac.data_world import WorldGaussianDataset  # noqa: E402
from gaussgen.generative_prior.cardiac.probe_world import WorldSubject  # noqa: E402

SCHEDULES = {'const': lambda t: 1.0, 'ramp1': lambda t: min(1.0, t / 0.9), 'ramp2': lambda t: min(1.0, t / 0.9) ** 2,
             'ramp5': lambda t: min(1.0, t / 0.9) ** 5, 'late50': lambda t: float(t >= 0.5 - 1e-9),
             'late80': lambda t: float(t >= 0.8 - 1e-9), 'const_clip': lambda t: 1.0,
             # variants of the update (VARIANTS: their own scale lists and meaning of the scale)
             'inner3': lambda t: 1.0, 'inner5': lambda t: 1.0, 'eclip02': lambda t: 1.0, 'eclip05': lambda t: 1.0,
             'adam': lambda t: 1.0, 'adam_late': lambda t: float(t >= 0.5 - 1e-9),
             'inner10': lambda t: 1.0, 'inner20': lambda t: 1.0, 'inner20_late': lambda t: float(t >= 0.8 - 1e-9),
             'inner50_late': lambda t: float(t >= 0.8 - 1e-9), 'inner50_lateB': lambda t: float(t >= 0.8 - 1e-9),
             'inner100_late': lambda t: float(t >= 0.8 - 1e-9), 'inner200_late': lambda t: float(t >= 0.8 - 1e-9),
             'inner500_late': lambda t: float(t >= 0.8 - 1e-9), 'inner1000_late': lambda t: float(t >= 0.8 - 1e-9),
             'inner2000_late': lambda t: float(t >= 0.8 - 1e-9), 'inner5000_late': lambda t: float(t >= 0.8 - 1e-9),
             'inner10000_late': lambda t: float(t >= 0.8 - 1e-9)}
# inner<K>: K gradient steps of size scale per Euler step; eclip<c>: every element of the guidance step clipped to
# +-0.0c (normalised units); adam: Adam-preconditioned guidance steps, scale = learning rate x 1000
VARIANTS = {'inner3': (1, 2, 3, 4), 'inner5': (1, 2, 3, 4), 'eclip02': (5, 10, 20, 50), 'eclip05': (5, 10, 20, 50),
            'adam': (1, 2, 5, 10, 20), 'adam_late': (1, 2, 5, 10, 20),
            'inner10': (0.5, 1, 2), 'inner20': (0.5, 1, 2), 'inner20_late': (0.5, 1, 2), 'inner50_late': (0.5, 1, 2),
            'inner50_lateB': (3, 4, 6), 'inner100_late': (1, 2, 4), 'inner200_late': (1, 2),
            'inner500_late': (1, 2), 'inner1000_late': (1, 2), 'inner2000_late': (2,),
            'inner5000_late': (2,), 'inner10000_late': (2,)}
LABELS = {'const': 'constant', 'ramp1': 'linear ramp', 'ramp2': 'quadratic ramp', 'ramp5': 'ramp as in training (power 5)',
          'late50': 'on from t = 0.5', 'late80': 'on from t = 0.8',
          'const_clip': 'constant, guidance step clipped to the Euler step', 'inner3': '3 gradient steps per sampling step',
          'inner5': '5 gradient steps per sampling step', 'eclip02': 'element-wise clip 0.02', 'eclip05': 'element-wise clip 0.05',
          'adam': 'Adam-preconditioned (scale = lr x 1000)', 'adam_late': 'Adam-preconditioned, on from t = 0.5'}
SCALES = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20)
KEYS = ('psnr', 'ssim', 'lpips', 'psnr_holdout', 'ssim_holdout', 'lpips_holdout', 'psnr_la', 'ssim_la', 'lpips_la')


def sample(run, cfg, gd, tok, dev, seed, lam, w, steps, clip=False, kind='plain'):
    g = torch.Generator(device=dev).manual_seed(int(seed))
    den, dt = run['den'], 1.0 / steps

    def grad_at(x):
        with torch.autocast('cuda', enabled=False), torch.enable_grad():
            return gd.renderer.batch_grad(x.float(), normaliser=gd.normaliser)

    with torch.autocast('cuda', torch.bfloat16):
        z = torch.randn((1, cfg.n_gaussians, cfg.c_gaussian), device=dev, generator=g)
        st = {}
        for i in range(steps):
            t = i * dt
            tt = torch.full((1,), t, device=dev)
            out, _ = gd.predict(den, z, tt, tok)
            v = model_to_velocity(out, z, tt, getattr(cfg, 'prediction', 'x')).float()
            s = lam * w(t)
            if kind != 'plain' and s > 0:
                z = z.float() + dt * v
                if kind.startswith('inner'):                                 # K plain steps, the clean estimate re-evaluated
                    for _ in range(int(kind[5:])):
                        z = z - s * grad_at(z + (1 - t - dt) * v)
                elif kind.startswith('eclip'):
                    c = float(kind[5:]) / 100.0
                    z = z - (s * grad_at(z + (1 - t - dt) * v)).clamp(-c, c)
                else:                                                        # adam
                    gk = grad_at(z + (1 - t - dt) * v)
                    k_ = st.get('k', 0) + 1
                    st['m'] = 0.9 * st.get('m', 0.0) + 0.1 * gk
                    st['v'] = 0.999 * st.get('v', 0.0) + 0.001 * gk * gk
                    z = z - (s * 1e-3) * (st['m'] / (1 - 0.9 ** k_)) / ((st['v'] / (1 - 0.999 ** k_)).sqrt() + 1e-8)
                    st['k'] = k_
                continue
            gx = grad_at(z.float() + (1 - t) * v) if s > 0 else None
            z = z + dt * v
            if gx is not None:
                gs = s * gx
                if clip:                                                 # at most as long as the Euler step
                    gs = gs * min(1.0, float((dt * v).norm() / (gs.norm() + 1e-12)))
                z = z - gs
    z = z.float()[0].cpu()
    return (z * run['stats'][1] + run['stats'][0]).numpy()


def aggregate(out):
    import pandas as pd
    rows = [json.loads(l) for f in sorted(out.glob('rows_*.jsonl')) for l in open(f)]
    d = pd.DataFrame(rows)
    n = d.subject.nunique()
    m = d.groupby(['schedule', 'scale'])[list(KEYS)].mean().reset_index()
    fids = {}
    ff = sorted(out.glob('feats_*.npz'))
    if ff:                                                                   # pooled FID per setting, as the paper
        F = [np.load(f) for f in ff]
        ref = {k: torch.as_tensor(np.concatenate([x[f'ref_{k}'] for x in F if f'ref_{k}' in x])) for k in ('sax', 'la')}
        names = sorted({k.rsplit('|', 1)[0] for x in F for k in x.files if '|' in k})
        for nm in names:
            for part, r_ in (('holdout', 'sax'), ('la', 'la')):
                fs = [x[f'{nm}|{part}'] for x in F if f'{nm}|{part}' in x.files]
                if fs:
                    fids.setdefault(nm, {})[f'fid_{part}'] = ce.fid(torch.as_tensor(np.concatenate(fs)), ref[r_])
            fids[nm]['fid_subjects'] = len(F)
    getf = lambda s_, lam: fids.get(f'{s_}_{lam:g}', fids.get(f'const_0', {}) if lam == 0 else {})   # noqa: E731
    base = m[m.scale == 0].iloc[0]
    res = dict(subjects=int(n), steps=int(d.steps.iloc[0]), baseline={**{k: float(base[k]) for k in KEYS}, **getf('const', 0.0)},
               schedules={s: {f'{r.scale:g}': {**{k: float(r[k]) for k in KEYS}, **getf(s, r.scale)}
                              for _, r in m[(m.schedule == s) & (m.scale > 0)].iterrows()}
                          for s in SCHEDULES})
    json.dump(res, open(out / 'guidance_sweep.json', 'w'), indent=1)
    print(n, 'subjects; baseline', {k: round(float(base[k]), 3) for k in ('psnr', 'psnr_holdout', 'psnr_la', 'lpips', 'lpips_holdout')})
    for s in SCHEDULES:
        t = m[(m.schedule == s) & (m.scale > 0)].sort_values('scale')
        if not len(t):
            continue
        print(f'{s:9s} scales ' + ' '.join(f'{v:5g}' for v in t.scale))
        print(f'{s:7s} seen ' + ' '.join(f'{v:5.2f}' for v in t.psnr) + ' | held ' + ' '.join(f'{v:5.2f}' for v in t.psnr_holdout))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--split', default='val')
    ap.add_argument('--holdout', default='stride2')
    ap.add_argument('--steps', type=int, default=100)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--n', type=int, default=16)
    ap.add_argument('--scales', default=','.join(str(s) for s in SCALES))
    ap.add_argument('--schedules', default=','.join(SCHEDULES))
    ap.add_argument('--aggregate', action='store_true')
    ap.add_argument('--fid', action='store_true', help='also keep the Inception features for FID (pooled in --aggregate)')
    ap.add_argument('--lams', default=None, help='only these scales for the schedules with their own list (e.g. 2)')
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.aggregate:
        return aggregate(out)
    dev = torch.device('cuda')
    run = load_run(Path(a.run), dev)
    cfg = run['cfg']
    cfg.lambda_pg = 0.0
    ds = WorldGaussianDataset(cfg.world_gaussians, cfg.world_images, a.split, image_size=cfg.image_size, stats=run['stats'])
    sr.set_layout('chol', ds.length_scale_mm, ds.min_scale_mm, ds.max_scale_mm, additive=ds.additive)
    sr.set_psf(bool(getattr(cfg, 'render_psf', False)), 8.0, ds.length_scale_mm)
    sr.set_render_method(getattr(cfg, 'render_method', ds.render_method))
    gfn = guidance_fn(run, dev)
    lp = ce.LPIPS(dev)
    inc = [ce.InceptionFeatures(dev)] if a.fid else None
    scales = [float(s) for s in a.scales.split(',')]
    ids = list(ds.ids)
    t0 = time.time()
    for i in range(a.start, min(len(ids), a.start + a.n)):
        f = out / f'rows_{i:04d}.jsonl'
        if f.exists():
            continue
        sid = ids[i]
        ws = WorldSubject(ds, sid, dev, a.holdout, ['psnr', 'ssim', 'lpips'] + (['fid'] if a.fid else []), parse_la_views('2ch,3ch,4ch'), lp,
                          extractors=inc)
        feats = {}
        if a.fid:
            refs = ws.ev.refs_by[inc[0].tag]
            feats.update({f'ref_{k}': refs[k].cpu().numpy() for k in ('sax', 'la') if refs.get(k) is not None})
        if not ws.held:
            continue
        e = ds.conditioning(sid)
        ki = torch.as_tensor(ws.kept)
        sl, geo, reg = ds._resize(e['slices'][ki], e['geometry'][ki], e['region'][ki])
        gd = gfn({'slices': sl, 'geometry': geo, 'region': reg, 'mask': torch.ones(len(ki), dtype=torch.bool)})
        with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
            tok = run['cond'](sl[None].to(dev), geo[None].to(dev), None)
        rows = []
        lams = [float(x) for x in a.lams.split(',')] if a.lams else None
        settings = [('const', 0.0)] + [(s, float(lam)) for s in a.schedules.split(',')
                                       for lam in ([x for x in VARIANTS[s] if float(x) in lams] if lams and s in VARIANTS else VARIANTS.get(s, scales))]
        for sched, lam in settings:
            with torch.no_grad():
                p = sample(run, cfg, gd, tok, dev, 0, lam, SCHEDULES[sched], a.steps, clip=sched.endswith('_clip'),
                           kind=sched.split('_')[0] if sched in VARIANTS else 'plain')
            r = ws.evaluate(ws.render_of(p))
            rows.append(dict(subject=i, schedule=sched, scale=lam, steps=a.steps, **{k: float(r[k]) for k in KEYS}))
            if a.fid:
                fe = ws.ev.features.get(inc[0].tag, {})
                for part in ('holdout', 'la'):
                    if fe.get(part) is not None:
                        feats[f'{sched}_{lam:g}|{part}'] = fe[part].cpu().numpy()
            if lam == 0.0:                                                   # the unguided sample belongs to every schedule
                rows += [dict(rows[-1], schedule=s) for s in a.schedules.split(',') if s != 'const']
        if a.fid:
            np.savez_compressed(out / f'feats_{i:04d}.npz', **feats)
        f.write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
        print(f'[{i + 1}] {time.time() - t0:.0f} s  unguided seen {rows[0]["psnr"]:.2f} held {rows[0]["psnr_holdout"]:.2f}', flush=True)
        del ws


if __name__ == '__main__':
    main()
