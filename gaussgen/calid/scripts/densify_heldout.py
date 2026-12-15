"""CaLID on the stacks of given slices exported by scripts/eval/calid_heldout.py (--stage export): every stack is
densified by --rounds bisections with the repository's own `Calid.upsample` (one pair at a time, DDIM steps as the
CaLID upsampler config), and the dense stack is written next to the input for the scoring stage.

Runs in the CaLID environment (its dependencies are not those of this repository):

    GAUSSGEN_CALID_ROOT=<root with MedCLDM/ and checkpoints/> ~/.conda/envs/calid/bin/python \
        -m gaussgen.calid.scripts.densify_heldout --dir runs/presentation_eval/grid_baselines/calid/val_ho-stride2

Input  <dir>/inputs/<subject>.npz : x (S, 128, 128) float32 in [0, 1] (LV blood pool at 0.5), given slices in order
Output <dir>/dense/<subject>.npz  : dense ((S - 1) 2^rounds + 1, 128, 128) float16 in [0, 1], seconds (rounds,) the
                                    cumulative time after each bisection round
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from gaussgen import paths
from gaussgen.calid.batched import batched_upsample
from gaussgen.calid.densify import from_model_output, to_model_input
from gaussgen.calid.model import load_calid


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dir', required=True)
    ap.add_argument('--rounds', type=int, default=3)
    ap.add_argument('--steps', type=int, default=8)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--n', type=int, default=10 ** 6)
    ap.add_argument('--raw', action='store_true', help='raw weights instead of the EMA')
    ap.add_argument('--batched', action='store_true',
                    help='gaussgen.calid.batched.batched_upsample: every slice inverted once and all pairs of a round sampled in one '
                         'batch (not bit-identical to Calid.upsample: the spherical interpolation angle is taken over the batch)')
    a = ap.parse_args()
    d = Path(a.dir); (d / 'dense').mkdir(parents=True, exist_ok=True)
    dev = 'cuda'
    torch.manual_seed(0)
    model, sampler, interp, _ = load_calid(medaekl_path=paths.CALID_ROOT / 'checkpoints' / 'aekl_2d.pt', ema=not a.raw, device=dev)
    todo = sorted((d / 'inputs').glob('*.npz'))[a.start:a.start + a.n]
    for i, f in enumerate(todo):
        o = d / 'dense' / f.name
        if o.exists():
            continue
        x = np.load(f)['x']                                                   # (S, H, W)
        sa = to_model_input(np.ascontiguousarray(x.transpose(1, 2, 0)), dev)  # (1, 3, S, H, W) in [-1, 1]
        secs = []
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(a.rounds):
            if a.batched:
                sa = batched_upsample(model, sampler, interp, sa, dev, scale=1, steps=a.steps, clip_denoised=False, alpha=0.5)
            else:
                sa = model.upsample(sa, sampler, interp, dev, scale=1, steps=a.steps, clip_denoised=False, alpha=0.5)
            torch.cuda.synchronize(); secs.append(time.time() - t0)
        dense = from_model_output(sa, range01=True).transpose(2, 0, 1)        # (S', H, W) in [0, 1]
        assert len(dense) == (len(x) - 1) * 2 ** a.rounds + 1
        tmp = o.with_suffix('.tmp.npz')
        np.savez_compressed(tmp, dense=np.clip(dense, 0, 1).astype(np.float16), seconds=np.asarray(secs, np.float32),
                            steps=a.steps, rounds=a.rounds, ema=not a.raw, batched=a.batched)
        tmp.rename(o)
        print(f'[{a.start + i + 1}] {f.stem}  {len(x)} -> {len(dense)} slices  {secs[-1]:.0f} s (first round {secs[0]:.1f} s)', flush=True)


if __name__ == '__main__':
    main()
