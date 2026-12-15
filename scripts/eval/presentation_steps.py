"""Quality against the number of sampling steps with the shared metrics (PSNR / SSIM / LPIPS on the held-out slices
and the long-axis views), for the time-against-quality comparison with the baselines.

    python scripts/eval/presentation_steps.py --run runs/lrz_ckpt/h2 --split val --holdout stride2 \
        --out assets/results/h2_val/steps_sweep.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from heldout_world import guidance_fn, load_run  # noqa: E402
from sampling_ablation import Sampler  # noqa: E402

from cardiac_eval import metrics as ce  # noqa: E402
from cardiac_eval.sax import parse_la_views  # noqa: E402
from gaussgen.generative_prior.cardiac import slice_render as sr  # noqa: E402
from gaussgen.generative_prior.cardiac.data_world import WorldGaussianDataset  # noqa: E402
from gaussgen.generative_prior.cardiac.probe_world import WorldSubject  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--split', default='val')
    ap.add_argument('--holdout', default='stride2')
    ap.add_argument('--subjects', type=int, default=100)
    ap.add_argument('--steps-list', default='1,2,3,5,10,25,50')
    a = ap.parse_args()
    dev = torch.device('cuda')
    run = load_run(Path(a.run), dev)
    cfg = run['cfg']
    ds = WorldGaussianDataset(cfg.world_gaussians, cfg.world_images, a.split, image_size=cfg.image_size, stats=run['stats'])
    sr.set_layout('chol', ds.length_scale_mm, ds.min_scale_mm, ds.max_scale_mm, additive=ds.additive)
    sr.set_psf(bool(getattr(cfg, 'render_psf', False)), 8.0, ds.length_scale_mm)
    sr.set_render_method(getattr(cfg, 'render_method', ds.render_method))
    gfn = guidance_fn(run, dev)
    lp = ce.LPIPS(dev)
    steps = [int(s) for s in a.steps_list.split(',')]
    rows = {s: [] for s in steps}
    for n, sid in enumerate(list(ds.ids)[:a.subjects]):
        ws = WorldSubject(ds, sid, dev, a.holdout, ['psnr', 'ssim', 'lpips'], parse_la_views('2ch,3ch,4ch'), lp)
        if not ws.held and a.holdout not in ('none', '0'):              # all slices given (none): scored on the given slices
            continue
        smp = Sampler(run, ds, ds.conditioning(sid), ws.kept, dev, gfn)
        for s in steps:
            rows[s].append(ws.evaluate(ws.render_of(smp.physical(smp.sample(s, seed=0)[0]))))
        if n % 20 == 0:
            print(n + 1, {s: round(rows[s][-1].get('psnr_holdout', rows[s][-1]['psnr']), 2) for s in steps}, flush=True)
        del ws
    keys = ['psnr', 'ssim', 'lpips', 'psnr_holdout', 'ssim_holdout', 'lpips_holdout', 'psnr_la', 'ssim_la', 'lpips_la']
    res = dict(run=str(a.run), step=int(run['step']), split=a.split, holdout=a.holdout, subjects=len(rows[steps[0]]),
               steps={str(s): {k: float(np.mean([r[k] for r in rows[s]])) for k in keys if all(k in r for r in rows[s])} for s in steps})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, 'w'), indent=1)
    print(json.dumps({s: round(v.get('psnr_holdout', v['psnr']), 3) for s, v in res['steps'].items()}))


if __name__ == '__main__':
    main()
