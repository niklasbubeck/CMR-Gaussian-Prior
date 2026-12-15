"""The batched slice renderer (cardiac/slice_render.py, BATCHED on) against the per-subject loops it replaces,
on real world-space batches with the training's forward model (chol layout, PSF on):

  * gradient channels  SliceRenderer.batch_grad at a noisy z_t: per-subject cosine and relative difference
  * rendering loss     train_cardiac.render_l1 at the conditioning and the held-out slices: the (B,) losses
                       and their gradient w.r.t. the parameters
  * time and peak memory of both paths

    python tests/gpu/check_batched_render.py [--batch 8] [--views 13] [--world-gaussians ...]
"""

from __future__ import annotations

import argparse
import sys
import time

import torch

from gaussgen.generative_prior.cardiac import slice_render as sr
from gaussgen.generative_prior.cardiac.data_world import WorldGaussianDataset
from gaussgen.generative_prior.flow.guidance import ParameterNormaliser
from gaussgen.generative_prior.scripts.train_cardiac import render_l1

FAIL = []


def check(name, ok, detail=''):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f'  ({detail})' if detail else ''), flush=True)
    if not ok:
        FAIL.append(name)


def timed(fn, reps):
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    for _ in range(reps):
        out = fn()
    torch.cuda.synchronize()
    return out, (time.perf_counter() - t) / reps, torch.cuda.max_memory_allocated() / 1e9


MODES = {'loop': (False, False), 'pixel': (True, False), 'blocks': (True, True)}


def both(fn, reps):
    """fn() with the per-subject loops, batched with the per-pixel gather and batched per block: the loop's
    result and the batched ones {mode: result}, times and memory printed."""
    res = {}
    for name, (on, blocks) in MODES.items():
        sr.BATCHED['on'], sr.BATCHED['blocks'] = on, blocks
        fn()                                                   # warm-up (compiles)
        res[name], dt, mem = timed(fn, reps)
        print(f"    {name:7s}  {dt * 1e3:8.1f} ms   peak {mem:5.2f} GB", flush=True)
    return res.pop('loop'), res


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--world-gaussians', default='data/worldspace_preprocess/mean_psf_gaussians_k1024')
    p.add_argument('--world-images', default='data/worldspace_preprocess/sa_la_lowmotion')
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--views', type=int, default=13, help='slice count of the batch (padded where a stack is shorter)')
    p.add_argument('--reps', type=int, default=5)
    a = p.parse_args()
    dev = torch.device('cuda')
    torch.manual_seed(0)

    ds = WorldGaussianDataset(a.world_gaussians, a.world_images, 'train', limit=max(64, a.batch), held_views=8,
                              stats_subjects=64)
    sr.set_layout('chol', ds.length_scale_mm, ds.min_scale_mm, ds.max_scale_mm, additive=ds.additive)
    sr.set_psf(True, 8.0, ds.length_scale_mm)
    batch = torch.utils.data.default_collate([{k: v for k, v in ds[(i, a.views)].items() if k != 'subject'}
                                              for i in range(a.batch)])
    batch = {k: v.to(dev) for k, v in batch.items()}
    norm = ParameterNormaliser(ds.mean, ds.std).to(dev)
    print(f'batch {a.batch} x {a.views} slices (padded: {int((~batch["mask"]).sum())}), '
          f'{batch["z1"].shape[1]} Gaussians, {torch.cuda.get_device_name()}', flush=True)

    # gradient channels at a noisy z_t (as train_cardiac computes them)
    t = torch.rand(a.batch, device=dev)[:, None, None]
    z_t = (1 - t) * torch.randn_like(batch['z1']) + t * batch['z1']
    rend = sr.renderer_from_batch(batch)
    print('  gradient channels', flush=True)
    g0, gs = both(lambda: rend.batch_grad(z_t, normaliser=norm), a.reps)
    for name, g1 in gs.items():
        cos = torch.nn.functional.cosine_similarity(g0.flatten(1), g1.flatten(1), dim=1)
        rel = (g0 - g1).norm(dim=(1, 2)) / g0.norm(dim=(1, 2)).clamp_min(1e-12)
        check(f'{name}: gradient channels match the loop', bool(cos.min() > 0.999) and bool(rel.max() < 0.02),
              f'cosine min {cos.min():.6f}, relative difference max {rel.max():.2e}')

    # rendering loss at the conditioning and held-out slices, with its gradient
    phys0 = norm.denormalise(batch['z1'] + 0.1 * torch.randn_like(batch['z1']))

    def loss_and_grad():
        phys = phys0.detach().requires_grad_(True)
        r = (render_l1(phys, batch['geometry'], batch['slices'], batch['mask'], batch['region'])
             + render_l1(phys, batch['held_geometry'], batch['held_slices'], batch['held_mask'],
                         batch['held_region']))
        g, = torch.autograd.grad(r.sum(), phys)
        return r.detach(), g

    print('  rendering loss (R_Seen + R_Held, forward and backward)', flush=True)
    (r0, h0), rs = both(loss_and_grad, a.reps)
    for name, (r1, h1) in rs.items():
        rel = ((r0 - r1).abs() / r0.abs().clamp_min(1e-12)).max()
        check(f'{name}: losses match the loop', bool(rel < 1e-3), f'max relative difference {rel:.2e}')
        cos = torch.nn.functional.cosine_similarity(h0.flatten(1), h1.flatten(1), dim=1)
        check(f'{name}: loss gradients match the loop', bool(cos.min() > 0.999), f'cosine min {cos.min():.6f}')

    print('ALL PASS' if not FAIL else f'{len(FAIL)} FAILED: {FAIL}')
    sys.exit(1 if FAIL else 0)


if __name__ == '__main__':
    main()
