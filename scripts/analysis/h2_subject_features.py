"""Subject-level h2 features for the downstream comparison: the Gaussian tokens after --layers, averaged over the
subject's Gaussians, at each t in --ts (target Gaussians noised with a fixed draw, conditioned on all SAX slices; the
forward pass of h2_representations.py). Also the model-free subject descriptors of h2_local_baseline.py (parameter
mean / std, intensity x distance histogram, DINOv2 mean).

    python scripts/analysis/h2_subject_features.py --run runs/lrz_ckpt/h2_latest --splits splits.csv --out feats_h2.npz
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from h2_local_baseline import subject as local_subject  # noqa: E402
from h2_representations import run_subject  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'eval'))
from heldout_world import guidance_fn, load_run  # noqa: E402

from gaussgen.generative_prior.cardiac import slice_render as sr  # noqa: E402
from gaussgen.generative_prior.cardiac.data_world import WorldGaussianDataset  # noqa: E402

DINO = 'data/worldspace_preprocess/dinov2_sax_f0_pca64_train.lmdb'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--splits', required=True, help='csv eid,split')
    ap.add_argument('--out', required=True)
    ap.add_argument('--ts', default='1.0,0.9')
    ap.add_argument('--layers', default='4,8,12')
    a = ap.parse_args()
    dev = torch.device('cuda')
    run = load_run(Path(a.run), dev)
    cfg = run['cfg']
    ts = [float(x) for x in a.ts.split(',')]
    layers = [int(x) for x in a.layers.split(',')]
    sp = pd.read_csv(a.splits, dtype=str)
    ds = {s: WorldGaussianDataset(cfg.world_gaussians, cfg.world_images, s, image_size=cfg.image_size, stats=run['stats'],
                                  semantic_lmdb=DINO, semantic_dims=64) for s in sp.split.unique()}
    d0 = next(iter(ds.values()))
    sr.set_layout('chol', d0.length_scale_mm, d0.min_scale_mm, d0.max_scale_mm, additive=d0.additive)
    sr.set_psf(bool(getattr(cfg, 'render_psf', False)), 8.0, d0.length_scale_mm)
    sr.set_render_method(getattr(cfg, 'render_method', d0.render_method))
    gfn = guidance_fn(run, dev)
    mean, std = run['stats'][0].numpy()[:10], run['stats'][1].numpy()[:10]
    rng = np.random.default_rng(0)
    feats, t0 = {}, time.time()
    for n, (sid, split) in enumerate(zip(sp.eid, sp.split)):
        # the model sees only the 10 Gaussian channels; the DINOv2 store is read for the local descriptors only
        dsx = ds[split]
        sem = dsx.semantic_dims
        dsx.semantic_dims = 0
        try:
            r = run_subject(run, dsx, sid, dev, gfn, ts, False, 1, rng)
        finally:
            dsx.semantic_dims = sem
        for t in ts:
            for l in layers:
                feats.setdefault(f'h2_t{t}_l{l}', []).append(r['pooled'][t][l])
        loc = local_subject(dsx, sid, mean, std, rng, 1)
        for k, v in loc['s'].items():
            feats.setdefault('local_' + k, []).append(v)
        if n % 200 == 0:
            print(f'  {n + 1}/{len(sp)} {time.time() - t0:.0f} s', flush=True)
    np.savez(a.out, eid=sp.eid.to_numpy(), **{k: np.stack(v) for k, v in feats.items()})
    print('wrote', a.out, {k: np.stack(v).shape for k, v in feats.items()})


if __name__ == '__main__':
    main()
