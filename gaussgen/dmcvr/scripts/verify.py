"""Checks of the DMCVR port on real slices (val split, first subjects):

1. against the reference code: the noise code of a slice, its reconstruction and the interpolated slice from this
   package equal those of the CaLID repository's SpacedSampler and SphericalLinearInterpolator driven as in its
   `DMCVR.interpolate` (the reference files are loaded from a checkout, --reference);
2. sanity: PSNR of the reconstruction of a slice through its own codes, and of the slice generated between its two
   neighbours against the acquired slice, next to linear interpolation.

    python -m gaussgen.dmcvr.scripts.verify --reference /path/to/calid
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

from gaussgen.dmcvr import interpolate, load_dmcvr, reconstruct
from gaussgen.dmcvr.interpolate import three
from gaussgen.dmcvr.sampler import BETA_END, BETA_START, N_TRAIN, ddim_invert


def load_file(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def reference(root: Path):
    """SpacedSampler and SphericalLinearInterpolator of the checkout, loaded file by file (its package imports the
    whole training framework)."""
    pkg = type(sys)('refsamplers'); pkg.__path__ = [str(root / 'src/samplers')]
    sys.modules['refsamplers'] = pkg
    load_file(root / 'src/samplers/guidance.py', 'refsamplers.guidance')
    sp = load_file(root / 'src/samplers/spaced_sampler.py', 'refsamplers.spaced_sampler')
    ip = load_file(root / 'src/interpolators/general.py', 'refinterp')
    betas = np.linspace(BETA_START ** 0.5, BETA_END ** 0.5, N_TRAIN, dtype=np.float64) ** 2
    return sp.SpacedSampler(betas), ip.SphericalLinearInterpolator()


def psnr(a, b):
    return float(10 * torch.log10(4.0 / ((a - b) ** 2).mean()))             # images in [-1, 1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--reference', default='/path/to/calid')
    ap.add_argument('--run', default='runs/lrz_ckpt/h2', help='only used to open the val split')
    ap.add_argument('--subjects', type=int, default=4)
    ap.add_argument('--steps', type=int, default=20)
    ap.add_argument('--fit', default='pad', choices=('pad', 'resize'), help='how the 111 px slices become 128 px')
    a = ap.parse_args()
    dev = torch.device('cuda')
    model = load_dmcvr(device=dev)
    print('model', model.info)

    sys.path.insert(0, 'scripts/eval')
    from heldout_world import load_run
    from gaussgen.generative_prior.cardiac.data_world import WorldGaussianDataset
    run = load_run(Path(a.run), dev)
    cfg = run['cfg']
    ds = WorldGaussianDataset(cfg.world_gaussians, cfg.world_images, 'val', image_size=cfg.image_size, stats=run['stats'])
    del run
    stacks = []
    for sid in list(ds.ids)[:a.subjects]:
        e = ds.conditioning(sid)
        x = e['slices'].float().to(dev).reshape(-1, *e['slices'].shape[-2:]) * 2 - 1      # (S, h, w) in [-1, 1]
        if a.fit == 'resize':
            x = torch.nn.functional.interpolate(x[:, None], size=(128, 128), mode='bilinear', align_corners=False)[:, 0]
        else:                                                                # native pixel size, black border
            ph, pw = 128 - x.shape[-2], 128 - x.shape[-1]
            x = torch.nn.functional.pad(x, (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2), value=-1.0)
        stacks.append(x)
    print('slices', tuple(stacks[0].shape), 'range', float(stacks[0].min()), float(stacks[0].max()))

    # 1. against the reference
    sampler, slerp_ref = reference(Path(a.reference))
    st = stacks[0]; m = len(st) // 2
    prev, nxt = three(st[m - 1][None]), three(st[m + 1][None])
    with torch.no_grad():
        ca, cb = model.condition(prev), model.condition(nxt)
        kw = dict(uncond=None, cfg_scale=1.0, cond_fn=None, clip_denoised=True, strength=1, progress=False)
        ra = sampler.ddim_reverse_sample(model, dev, steps=a.steps, batch_size=1, cond=ca, x=prev, **kw)['out']
        rb = sampler.ddim_reverse_sample(model, dev, steps=a.steps, batch_size=1, cond=cb, x=nxt, **kw)['out']
        xt = slerp_ref(x0_1=prev, x0_2=nxt, xt_1=ra, xt_2=rb, alpha=0.5)
        cond = {k: 0.5 * ca[k] + 0.5 * cb[k] for k in ca}
        ref_mid = sampler.ddim_sample(model, dev, steps=a.steps, batch_size=1, x_size=xt.shape[1:], cond=cond, x_T=xt, **kw)['out']
        ref_rec = sampler.ddim_sample(model, dev, steps=a.steps, batch_size=1, x_size=ra.shape[1:], cond=ca, x_T=ra, **kw)['out']
        mine_T = ddim_invert(model, prev, ca, a.steps)
        mine_mid = interpolate(model, st[m - 1][None], st[m + 1][None], 0.5, a.steps)
        mine_rec = reconstruct(model, st[m - 1][None], a.steps)
    d = dict(noise_code=float((mine_T - ra).abs().max()), reconstruction=float((mine_rec - ref_rec.mean(1)).abs().max()),
             interpolation=float((mine_mid - ref_mid.mean(1)).abs().max()))
    print('max |this package - reference| (images in [-1, 1]):', {k: f'{v:.2e}' for k, v in d.items()})
    assert max(d.values()) < 1e-3, 'the port does not reproduce the reference sampler'

    # 2. sanity on acquired slices
    rec, mid, lin = [], [], []
    for st in stacks:
        for k in range(1, len(st) - 1):
            with torch.no_grad():
                rec.append(psnr(reconstruct(model, st[k][None], a.steps)[0], st[k]))
                mid.append(psnr(interpolate(model, st[k - 1][None], st[k + 1][None], 0.5, a.steps)[0].clamp(-1, 1), st[k]))
            lin.append(psnr(0.5 * (st[k - 1] + st[k + 1]), st[k]))
    print(f'{len(rec)} slices of {len(stacks)} subjects, {a.steps} DDIM steps, whole 128 x 128 image, inputs as [0, 1] * 2 - 1, {a.fit}:')
    print(f'  reconstruction of a slice through its own codes  {np.mean(rec):.2f} dB')
    print(f'  slice generated between its two neighbours       {np.mean(mid):.2f} dB')
    print(f'  linear interpolation of the two neighbours       {np.mean(lin):.2f} dB')


if __name__ == '__main__':
    main()
