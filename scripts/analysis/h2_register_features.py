"""Subject-level features from the register tokens, for the downstream comparison (downstream_probes.py): the 32
register tokens after --layers at t = 1 (the forward pass of h2_subject_features.py: the subject's own Gaussians,
conditioned on all SAX slices), averaged over the registers. Saved next to feats_h2.npz, same subjects and order.
--check compares the mean Gaussian token of the first subjects with the stored feats_h2.npz (same checkpoint?).

    python scripts/analysis/h2_register_features.py --run runs/lrz_ckpt/h2_latest --splits splits.csv --out feats_h2_registers.npz --check feats_h2.npz
    -> {eid, h2_reg_t1.0_l<layer>: (subjects, d)}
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
import h2_representations as H  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'eval'))
from heldout_world import guidance_fn, load_run  # noqa: E402

from gaussgen.generative_prior.cardiac import slice_render as sr  # noqa: E402
from gaussgen.generative_prior.cardiac.data_world import WorldGaussianDataset  # noqa: E402


class RegHooks(H.Hooks):
    """Also keeps the register tokens after every block (class attribute `store`: {block: (R, d)})."""
    store = {}

    def _out(self, i):
        def f(m, args, out):
            self.h[i] = out[0, :self.G].float().cpu()
            RegHooks.store[i] = out[0, self.G:self.G + self.R].float().cpu()
        return f


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', required=True)
    ap.add_argument('--splits', required=True, help='csv eid,split')
    ap.add_argument('--out', required=True)
    ap.add_argument('--layers', default='4,8,12')
    ap.add_argument('--check', default=None, help='feats_h2.npz of the same run and subjects')
    a = ap.parse_args()
    dev = torch.device('cuda')
    run = load_run(Path(a.run), dev)
    cfg = run['cfg']
    layers = [int(x) for x in a.layers.split(',')]
    sp = pd.read_csv(a.splits, dtype=str)
    ds = {s: WorldGaussianDataset(cfg.world_gaussians, cfg.world_images, s, image_size=cfg.image_size, stats=run['stats'])
          for s in sp.split.unique()}
    d0 = next(iter(ds.values()))
    sr.set_layout('chol', d0.length_scale_mm, d0.min_scale_mm, d0.max_scale_mm, additive=d0.additive)
    sr.set_psf(bool(getattr(cfg, 'render_psf', False)), 8.0, d0.length_scale_mm)
    sr.set_render_method(getattr(cfg, 'render_method', d0.render_method))
    gfn = guidance_fn(run, dev)
    H.Hooks = RegHooks
    rng = np.random.default_rng(0)
    ref = np.load(a.check, allow_pickle=True) if a.check else None
    feats, t0, worst = {}, time.time(), 0.0
    for n, (sid, split) in enumerate(zip(sp.eid, sp.split)):
        r = H.run_subject(run, ds[split], sid, dev, gfn, [1.0], False, 1, rng)
        for l in layers:
            feats.setdefault(f'h2_reg_t1.0_l{l}', []).append(RegHooks.store[l].mean(0).numpy())
        if ref is not None and n < 20:
            worst = max(worst, float(np.abs(r['pooled'][1.0][8] - ref['h2_t1.0_l8'][n]).max()) / float(np.abs(ref['h2_t1.0_l8'][n]).mean()))
            if n == 19:
                print(f'  check: the mean Gaussian token (layer 8) of the first 20 subjects differs from {a.check} by at most '
                      f'{worst:.4f} of its mean magnitude', flush=True)
        if n % 400 == 0:
            print(f'  {n + 1}/{len(sp)} {time.time() - t0:.0f} s', flush=True)
    np.savez(a.out, eid=sp.eid.to_numpy(), run=run['name'], step=int(run['step']), **{k: np.stack(v) for k, v in feats.items()})
    print('wrote', a.out, f'({run["name"]}@{run["step"]})', {k: np.stack(v).shape for k, v in feats.items()})


if __name__ == '__main__':
    main()
