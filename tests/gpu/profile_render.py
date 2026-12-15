"""torch.profiler tables of the slice renderer on a real world-space batch (gradient channels and the
rendering loss), for each render mode: where the time goes.

    python tests/gpu/profile_render.py [--batch 8] [--views 13]
"""

from __future__ import annotations

import argparse

import torch
from torch.profiler import ProfilerActivity, profile

from gaussgen.generative_prior.cardiac import slice_render as sr
from gaussgen.generative_prior.cardiac.data_world import WorldGaussianDataset
from gaussgen.generative_prior.flow.guidance import ParameterNormaliser
from gaussgen.generative_prior.scripts.train_cardiac import render_l1


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--world-gaussians', default='data/worldspace_preprocess/mean_psf_gaussians_k1024')
    p.add_argument('--world-images', default='data/worldspace_preprocess/sa_la_lowmotion')
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--views', type=int, default=13)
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
    t = torch.rand(a.batch, device=dev)[:, None, None]
    z_t = (1 - t) * torch.randn_like(batch['z1']) + t * batch['z1']
    rend = sr.renderer_from_batch(batch)
    phys0 = norm.denormalise(batch['z1'] + 0.1 * torch.randn_like(batch['z1']))

    def step():
        rend.batch_grad(z_t, normaliser=norm)
        phys = phys0.detach().requires_grad_(True)
        r = render_l1(phys, batch['geometry'], batch['slices'], batch['mask'], batch['region'])
        torch.autograd.grad(r.sum(), phys)

    for name, (on, blocks) in {'loop': (False, False), 'pixel': (True, False), 'blocks': (True, True)}.items():
        sr.BATCHED['on'], sr.BATCHED['blocks'] = on, blocks
        for _ in range(3):
            step()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(3):
                step()
            torch.cuda.synchronize()
        ka = prof.key_averages()
        cuda_total = sum(e.self_device_time_total for e in ka) / 3e3
        cpu_total = max(e.cpu_time_total for e in ka) / 3e3
        print(f'\n===== {name}: GPU busy {cuda_total:.1f} ms per step, longest CPU op {cpu_total:.1f} ms', flush=True)
        print(ka.table(sort_by='self_device_time_total', row_limit=15, max_name_column_width=60), flush=True)
        print(ka.table(sort_by='self_cpu_time_total', row_limit=12, max_name_column_width=60), flush=True)


if __name__ == '__main__':
    main()
