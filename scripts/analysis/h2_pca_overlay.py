"""DINO-style PCA maps on the SAX slices: the first three principal components of a representation as RGB, blended
over the MR image, for DINOv2 (16 x 16 token maps of e1's semantic store), ViTa (token maps of the ED block from
vita_at_gaussians.slice_tokens, saved as <out>/vita_<sid>.npz) and h2 (the Gaussian tokens after --layers at t = 1,
rendered onto each slice with the Gaussians' own normalised mixture weights: an "h2 feature field"). One PCA per
representation, fitted jointly over the subjects so that colours are comparable between them.

    python scripts/analysis/h2_pca_overlay.py --run runs/lrz_ckpt/h2_latest --out runs/lrz_ckpt/h2_latest/repr/pca_overlay
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parent))
from h2_representations import run_subject  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'eval'))
from heldout_world import guidance_fn, load_run  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'data'))
from pack_dinov2_semantic import read as dino_read  # noqa: E402

from gaussgen.generative_prior.cardiac import slice_render as sr  # noqa: E402
from gaussgen.generative_prior.cardiac.data_world import WorldGaussianDataset  # noqa: E402

DINO = 'data/worldspace_preprocess/dinov2_sax_f0_pca64_train.lmdb'


def rgb_pca(fit_rows):
    """A PCA(3) fitted on fit_rows and a function mapping features to RGB in [0, 1] (2-98 % percentiles of the fit)."""
    mu, sd = fit_rows.mean(0), fit_rows.std(0) + 1e-6
    p = PCA(3).fit((fit_rows - mu) / sd)
    Z = p.transform((fit_rows - mu) / sd)
    lo, hi = np.percentile(Z, 2, 0), np.percentile(Z, 98, 0)
    return lambda X: np.clip((p.transform((X - mu) / sd) - lo) / (hi - lo), 0, 1)


def token_map_to_image(feat_rgb, H, W, i0=0, j0=0, padded=None):
    """(S, 16, 16, 3) token colours -> (S, H, W, 3): bilinear to the (padded) grid, then cropped to the image."""
    t = torch.from_numpy(feat_rgb).permute(0, 3, 1, 2).float()
    if padded:
        up = F.interpolate(t, size=(padded, padded), mode='bilinear', align_corners=False)
        up = up[:, :, i0:i0 + H, j0:j0 + W]
    else:
        up = F.interpolate(t, size=(H, W), mode='bilinear', align_corners=False)
    return up.permute(0, 2, 3, 1).numpy()


def gaussian_field(colors, mus, cov, affine, H, W, k):
    """(H, W, 3) normalised-mixture field of the Gaussians' colours on slice k, and the summed weight (coverage)."""
    ii, jj = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
    pix = (affine @ np.c_[ii.ravel(), jj.ravel(), np.full(ii.size, k), np.ones(ii.size)].T).T[:, :3]
    P = torch.linalg.inv(torch.as_tensor(cov, dtype=torch.float64))
    d = torch.as_tensor(pix)[:, None] - torch.as_tensor(mus)[None]             # (Npix, K, 3)
    q = torch.einsum('nki,kij,nkj->nk', d, P, d)
    w = torch.exp(-0.5 * q)
    s = w.sum(1, keepdim=True)
    f = (w @ torch.as_tensor(colors, dtype=torch.float64)) / s.clamp_min(1e-12)
    return f.view(H, W, 3).numpy(), s.view(H, W).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--subjects', required=True, help='comma-separated subject ids (val split)')
    ap.add_argument('--layers', default='4,8,12')
    ap.add_argument('--alpha', type=float, default=0.6)
    a = ap.parse_args()
    out = Path(a.out)
    sids = a.subjects.split(',')
    layers = [int(x) for x in a.layers.split(',')]
    dev = torch.device('cuda')
    run = load_run(Path(a.run), dev)
    cfg = run['cfg']
    ds = WorldGaussianDataset(cfg.world_gaussians, cfg.world_images, 'val', image_size=cfg.image_size, stats=run['stats'])
    sr.set_layout('chol', ds.length_scale_mm, ds.min_scale_mm, ds.max_scale_mm, additive=ds.additive)
    sr.set_psf(bool(getattr(cfg, 'render_psf', False)), 8.0, ds.length_scale_mm)
    sr.set_render_method(getattr(cfg, 'render_method', ds.render_method))
    gfn = guidance_fn(run, dev)
    G = cfg.n_gaussians // cfg.patch_size
    S = {}
    for sid in sids:
        im = nib.load(str(Path(cfg.world_images) / sid / 'SAX.nii.gz'))
        img = np.asarray(im.dataobj)[..., 0].astype(np.float32) / 255.0                  # (H, W, S) ED
        reg = np.asarray(nib.load(str(Path(cfg.world_images) / sid / 'SAX_region.nii.gz')).dataobj)
        reg = (reg[..., 0] if reg.ndim == 4 else reg) > 0                                 # the sampling region
        z = np.load(Path(cfg.world_gaussians) / sid / 'gaussians.npz')
        r = run_subject(run, ds, sid, dev, gfn, [1.0], False, G, np.random.default_rng(0))
        order = np.argsort(r['pick'])                                                     # tokens back in Gaussian order
        tok = {l: r['tokens'][1.0][l][order] for l in layers}
        dino, _, _ = dino_read(DINO, sid)
        v = np.load(out / f'vita_{sid}.npz')
        S[sid] = dict(img=img, reg=reg, affine=im.affine, mus=z['mus'], cov=z['cov'] + z['psf_cov'], tok=tok, dino=dino,
                      vita=v['feat'].astype(np.float32), i0=int(v['i0']), j0=int(v['j0']))
    maps = {}
    f_d = rgb_pca(np.concatenate([S[s]['dino'].reshape(-1, S[s]['dino'].shape[-1]) for s in sids]))
    f_v = rgb_pca(np.concatenate([S[s]['vita'].reshape(-1, 1025) for s in sids]))
    f_h = {l: rgb_pca(np.concatenate([S[s]['tok'][l] for s in sids])) for l in layers}
    for sid in sids:
        x = S[sid]; H, W, nS = x['img'].shape
        d = f_d(x['dino'].reshape(-1, x['dino'].shape[-1])).reshape(*x['dino'].shape[:3], 3)
        vv = f_v(x['vita'].reshape(-1, 1025)).reshape(*x['vita'].shape[:3], 3)
        maps[sid] = {'DINOv2': token_map_to_image(d, H, W),
                     'ViTa': token_map_to_image(vv, H, W, x['i0'], x['j0'], padded=128)}
        for l in layers:
            cols = f_h[l](x['tok'][l])
            fields = [gaussian_field(cols, x['mus'], x['cov'], x['affine'], H, W, k)[0] for k in range(nS)]
            maps[sid][f'h2 layer {l}'] = np.stack(fields)
    for n_, sid in enumerate(sids):
        x = S[sid]; H, W, nS = x['img'].shape
        ks = [1, nS // 2, nS - 2]
        cols = ['MR image (ED)', 'DINOv2', 'ViTa'] + [f'h2 layer {l}' for l in layers]
        fig, ax = plt.subplots(len(ks), len(cols), figsize=(2.6 * len(cols), 2.75 * len(ks)), squeeze=False)
        for r_, k in enumerate(ks):
            g = x['img'][..., k]
            for c_, name in enumerate(cols):
                axx = ax[r_, c_]
                if c_ == 0:
                    axx.imshow(g, cmap='gray', vmin=0, vmax=1)
                else:
                    m = np.clip(maps[sid][name][k], 0, 1)
                    rgba = np.concatenate([m, (a.alpha * x['reg'][..., k])[..., None]], -1)   # only inside the region
                    axx.imshow(g, cmap='gray', vmin=0, vmax=1)
                    axx.imshow(rgba)
                if r_ == 0:
                    axx.set_title(name, fontsize=10)
                if c_ == 0:
                    axx.set_ylabel(['base', 'middle', 'apex'][r_], fontsize=10)
                axx.set_xticks([]); axx.set_yticks([])
        fig.suptitle(f'Val subject {chr(ord("A") + n_)}: first three principal components as RGB over the ED slice '
                     f'(sampling region; one PCA per representation, shared by the subjects; h2 at t = 1, through the slice profile)', fontsize=10)
        fig.tight_layout()
        p = out / f'pca_overlay_{chr(ord("A") + n_)}.png'
        fig.savefig(p, dpi=110); plt.close(fig)
        print('wrote', p, flush=True)


if __name__ == '__main__':
    main()
