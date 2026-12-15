"""PCA feature maps rendered with the model's own forward model. The first three principal components of each
representation as RGB (one PCA per representation, fitted jointly over the subjects), shown as colour x brightness:

  * acquired SAX slices (base / middle / apex), at --up x the native resolution: brightness = the MR image, colour =
    DINOv2 / ViTa token maps (bilinear) or the h2 feature field;
  * the subject's real 2-, 3- and 4-chamber long-axis planes (h2 is conditioned on SAX only): for h2, brightness =
    the Gaussians' own rendered intensity, colour = the h2 feature field; the real LAX image is shown for reference.
    DINOv2 is applied to the real LAX images (dino_lax_<sid>.npz from dino_lax_tokens.py: the encoder, preprocessing
    and PCA of the SAX store). ViTa is run once with all three real LAX views in its LAX slots (vita_lax_<sid>.npz),
    so its LAX rows are its own token maps of the views.
  * optional: --between adds a plane half-way between two SAX slices (no image there: only h2 has features), and
    --vita-sax-only a second ViTa column, the run with empty LAX slots (vita_<sid>.npz).

h2 feature field: the Gaussian tokens after --layers at t = 1, rendered exactly like the intensity (32 nearest
Gaussians per pixel, normalised mixture, slice profile / PSF), with the PCA colour as the Gaussians' feature. Model-free
control, rendered the same way and shown first in our group of columns: the PCA of each Gaussian's own 10 parameters
(what the denoiser is given; --own-params adds position + intensity only, --no-gaussian-params drops the control).

    python scripts/analysis/h2_pca_render.py --run runs/lrz_ckpt/h2_latest --out runs/lrz_ckpt/h2_latest/repr/pca_overlay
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from h2_pca_overlay import DINO, rgb_pca  # noqa: E402

VIEWS = ('2ch', '3ch', '4ch')
import h2_representations as HR  # noqa: E402  (H is a height below)
from h2_representations import run_subject  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'eval'))
from heldout_world import guidance_fn, load_run  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'data'))
from pack_dinov2_semantic import read as dino_read  # noqa: E402

from gaussgen.generative_prior.cardiac import slice_render as sr  # noqa: E402
from gaussgen.generative_prior.cardiac.data_world import WorldGaussianDataset  # noqa: E402


class RegisterAttention(HR.Hooks):
    """Keeps, per block, how the register tokens attend to the Gaussian tokens: (registers, Gaussians), mean over the
    heads, renormalised over the Gaussian keys (class attribute `store`). Nothing else of the attention is kept."""
    store = {}

    def _att(self, i):
        def f(m, args, out):
            from gaussgen.generative_prior.model.rope import apply_rope
            x, rope = args[0], args[2]
            with torch.no_grad(), torch.autocast('cuda', enabled=False):
                B, L, _ = x.shape
                q, k, _v = m.qkv(x.float()).view(B, L, 3, m.n_heads, m.head_dim).unbind(2)
                q, k = m.q_norm(q).transpose(1, 2), m.k_norm(k).transpose(1, 2)
                rc = tuple(r.float() for r in rope)
                q, k = apply_rope(q, *rc)[0], apply_rope(k, *rc)[0]
                a = (q[:, self.G:self.G + self.R] @ k.transpose(-1, -2) / m.head_dim ** 0.5).softmax(-1)[..., :self.G]
                RegisterAttention.store[i] = (a / a.sum(-1, keepdim=True)).mean(0).cpu().numpy()
                self.a[i], self.heads[i] = torch.zeros(1), {}
        return f


def plane_grid(A, k, H, W, up):
    """(H*up, W*up, 3) world positions (mm) of slice k (may be fractional) of a stack with affine A, at up x."""
    i = (np.arange(H * up) + 0.5) / up - 0.5
    j = (np.arange(W * up) + 0.5) / up - 0.5
    ii, jj = np.meshgrid(i, j, indexing='ij')
    p = A @ np.stack([ii, jj, np.full_like(ii, k), np.ones_like(ii)]).reshape(4, -1)
    return p[:3].T.reshape(H * up, W * up, 3)


@torch.no_grad()
def render_fields(params, grid_mm, L, chans, dev):
    """Normalised-mixture renders (the model's forward model: PSF, 32 nearest Gaussians) of the intensity and of
    each column of chans (K, C) on one plane; returns (h, w) intensity in [0, 1] and (h, w, C)."""
    h, w, _ = grid_mm.shape
    ph, pw = (-h) % 4, (-w) % 4                                     # block_neighbours needs multiples of 4
    g = np.pad(grid_mm, ((0, ph), (0, pw), (0, 0)), mode='edge')
    grid = torch.as_tensor(g / L, dtype=torch.float32, device=dev)[None]
    st = sr.params_to_state(params, psf_cov=sr.grid_psf_cov(grid) if sr.PSF['on'] else None)
    idx = sr.block_neighbours(grid, st['x'], 4, 64, 32)
    q = grid.reshape(-1, 3)
    shp = grid.shape[1:3]
    I = sr._mixture_at(q, st['x'], st['Sigma'], st['w'], st['feat'][:, 0], idx).view(shp)
    C = torch.stack([sr._mixture_at(q, st['x'], st['Sigma'], st['w'], torch.as_tensor(c, dtype=torch.float32, device=dev), idx)
                     for c in chans.T], -1).view(*shp, -1)
    return ((I + 1) / 2).clamp(0, 1)[:h, :w].cpu().numpy(), C[:h, :w].cpu().numpy()


def up_map(rgb, H, W, up, i0=0, j0=0, padded=None):
    """(16, 16, 3) token colours -> (H*up, W*up, 3), bilinear (over the padded grid for ViTa)."""
    t = torch.from_numpy(rgb).permute(2, 0, 1)[None].float()
    if padded:
        u = F.interpolate(t, size=(padded * up, padded * up), mode='bilinear', align_corners=False)
        u = u[..., i0 * up:(i0 + H) * up, j0 * up:(j0 + W) * up]
    else:
        u = F.interpolate(t, size=(H * up, W * up), mode='bilinear', align_corners=False)
    return u[0].permute(1, 2, 0).numpy()


def compose(rgb, bright, mask, bg=None):
    """Colour x brightness inside mask; outside, the grey background (default: the brightness), dimmed."""
    b = np.clip(bright, 0, 1)[..., None]
    out = np.clip(rgb, 0, 1) * (0.45 + 0.75 * b)
    g = np.clip(bright if bg is None else bg, 0, 1)[..., None]
    return np.clip(np.where(mask[..., None], out, np.repeat(g * 0.6, 3, -1)), 0, 1)


def nearest(vol, A, pts):
    """Nearest-voxel lookup of vol (H, W, S) at world points (N, 3); 0 outside."""
    ijk = np.rint((np.linalg.inv(A) @ np.c_[pts, np.ones(len(pts))].T)[:3].T).astype(int)
    ok = np.all((ijk >= 0) & (ijk < np.array(vol.shape[:3])), 1)
    out = np.zeros(len(pts), vol.dtype)
    out[ok] = vol[ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]]
    return out


def ed(path):
    im = nib.load(str(path))
    v = np.asarray(im.dataobj)
    return (v[..., 0] if v.ndim == 4 else v), im.affine


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--split', default='val')
    ap.add_argument('--out', required=True)
    ap.add_argument('--subjects', required=True, help='comma-separated subject ids (val split)')
    ap.add_argument('--layers', default='4,8,12')
    ap.add_argument('--up', type=int, default=2)
    ap.add_argument('--no-gaussian-params', action='store_true',
                    help="leave out the model-free column: the PCA of each Gaussian's own 10 parameters, rendered like our features")
    ap.add_argument('--own-params', action='store_true', help='also add the PCA of position + intensity only')
    ap.add_argument('--registers', default='', help='layers (comma-separated) for columns of the register tokens: every Gaussian is '
                    'described by the attention it receives from each of the registers (log, one value per register), PCA as colour')
    ap.add_argument('--suffix', default='', help='appended to the output file names')
    ap.add_argument('--between', action='store_true', help='add the row half-way between two SAX slices (features of h2 only)')
    ap.add_argument('--vita-sax-only', action='store_true', help='add the ViTa column of the run with empty LAX slots')
    a = ap.parse_args()
    out, up = Path(a.out), a.up
    sids = a.subjects.split(',')
    layers = [int(x) for x in a.layers.split(',')]
    reg_layers = [int(x) for x in a.registers.split(',') if x]
    dev = torch.device('cuda')
    run = load_run(Path(a.run), dev)
    cfg = run['cfg']
    ds = WorldGaussianDataset(cfg.world_gaussians, cfg.world_images, a.split, image_size=cfg.image_size, stats=run['stats'])
    sr.set_layout('chol', ds.length_scale_mm, ds.min_scale_mm, ds.max_scale_mm, additive=ds.additive)
    sr.set_psf(bool(getattr(cfg, 'render_psf', False)), 8.0, ds.length_scale_mm)
    sr.set_render_method('knn')
    gfn = guidance_fn(run, dev)
    L = ds.length_scale_mm
    root = Path(cfg.world_images)
    S = {}
    for sid in sids:
        img, A = ed(root / sid / 'SAX.nii.gz')
        reg, _ = ed(root / sid / 'SAX_region.nii.gz')
        LX = {}
        for v in VIEWS:
            lax, Al = ed(root / sid / f'LAX_{v}.nii.gz')
            lreg, _ = ed(root / sid / f'LAX_{v}_region.nii.gz')
            LX[v] = dict(lax=lax[..., 0].astype(np.float32) / 255.0, lreg=lreg > 0, Al=Al)
        if reg_layers:                                                            # run_subject builds its hooks from the module's name
            HR.Hooks = RegisterAttention
        r = HR.run_subject(run, ds, sid, dev, gfn, [1.0], bool(reg_layers), cfg.n_gaussians, np.random.default_rng(0))
        order = np.argsort(r['pick'])
        S[sid] = dict(img=img.astype(np.float32) / 255.0, reg=reg > 0, A=A, LX=LX, params=torch.as_tensor(ds._read_params(sid)[:, :10], device=dev),
                      tok={l: r['tokens'][1.0][l][order] for l in layers}, dino=dino_read(DINO, sid)[0],
                      regatt={l: np.log(RegisterAttention.store[l].T + 1e-8) for l in reg_layers},   # (Gaussians, registers)
                      vita=np.load(out / f'vita_lax_{sid}.npz'), vita_sax=np.load(out / f'vita_{sid}.npz'),
                      dino_lax=np.load(out / f'dino_lax_{sid}.npz') if (out / f'dino_lax_{sid}.npz').exists() else None)
    # DINOv2: one PCA over its SAX token maps and, where computed, its token maps of the real LAX views
    f_d = rgb_pca(np.concatenate([S[s]['dino'].reshape(-1, S[s]['dino'].shape[-1]) for s in sids]
                                 + [S[s]['dino_lax'][f'lax_{v}'].astype(np.float32).reshape(-1, S[s]['dino'].shape[-1])
                                    for s in sids if S[s]['dino_lax'] is not None for v in VIEWS]))
    # one PCA for both ViTa variants (LAX slots empty / filled with the real views), so their colours compare; the
    # variant with empty slots stays in the fit when its column is not shown, so the colours do not depend on that
    f_v = rgb_pca(np.concatenate([S[s]['vita'][k].astype(np.float32).reshape(-1, 1025) for s in sids for k in ['feat'] + [f'lax_{v}' for v in VIEWS]]
                                 + [S[s]['vita_sax']['feat'].astype(np.float32).reshape(-1, 1025) for s in sids]))
    f_h = {l: rgb_pca(np.concatenate([S[s]['tok'][l] for s in sids])) for l in layers}
    f_r = {l: rgb_pca(np.concatenate([S[s]['regatt'][l] for s in sids])) for l in reg_layers}
    REG = {l: f'Registers\n(attention, layer {l})' for l in reg_layers}
    # model-free controls: each Gaussian's own parameters (position + intensity; all 10), same PCA colouring
    OWN = {} if a.no_gaussian_params else {'Gaussians\n(10 parameters)': list(range(10))}
    if a.own_params:
        OWN['Gaussians\n(position + intensity)'] = [0, 1, 2, 9]
    f_o = {n: rgb_pca(np.concatenate([S[s]['params'].cpu().numpy()[:, c] for s in sids])) for n, c in OWN.items()}
    feat_cols = [f'Ours, layer {l}' for l in layers] + list(OWN) + list(REG.values())
    VS, VL = 'ViTa\n(SAX input only)', 'ViTa\n(SAX + LAX input)'
    cols = ['image', 'DINOv2'] + ([VS] if a.vita_sax_only else []) + [VL] + list(OWN) + [f'Ours, layer {l}' for l in layers] + list(REG.values())
    for n_, sid in enumerate(sids):
        x = S[sid]
        H, W, nS = x['img'].shape
        pr = x['params'].cpu().numpy()
        chans = np.concatenate([f_h[l](x['tok'][l]) for l in layers] + [f_o[n](pr[:, c]) for n, c in OWN.items()]
                               + [f_r[l](x['regatt'][l]) for l in reg_layers], 1)
        m = nS // 2
        rows = ([('Base', 1.0), ('Middle', float(m))] + ([(f'between {m} and {m + 1}', m + 0.5)] if a.between else [])
                + [('Apex', float(nS - 2))] + [(f'{v[0]}-chamber LAX', v) for v in VIEWS])
        # between the reference / baselines and our columns: twice the usual whitespace (a spacer column of no width,
        # so the gap is the two column gaps on its sides)
        first_ours, GAP = len(cols) - len(feat_cols), 0.001
        fig, ax = plt.subplots(len(rows), len(cols) + 1, figsize=(2.55 * (len(cols) + GAP), 2.7 * len(rows)), squeeze=False,
                               gridspec_kw={'width_ratios': [1] * first_ours + [GAP] + [1] * len(feat_cols)})
        for a_ in ax[:, first_ours]:
            a_.axis('off')
        for ri, (name, k) in enumerate(rows):
            view = k if isinstance(k, str) else None
            if view:                                                                # a real LAX plane
                lv = x['LX'][view]; k = None
                lh, lw = lv['lax'].shape[:2]
                g = plane_grid(lv['Al'], 0, lh, lw, up)
                bright_ref = F.interpolate(torch.from_numpy(lv['lax'])[None, None], scale_factor=up, mode='bilinear')[0, 0].numpy()
                mask = nearest(lv['lreg'].astype(np.uint8), lv['Al'], g.reshape(-1, 3)).reshape(g.shape[:2]) > 0
            else:
                g = plane_grid(x['A'], k, H, W, up)
                kk = int(np.floor(k)), int(np.ceil(k))
                mask = np.repeat(np.repeat(x['reg'][..., kk[0]] & x['reg'][..., kk[1]], up, 0), up, 1)
                bright_ref = (F.interpolate(torch.from_numpy(x['img'][..., kk[0]])[None, None], scale_factor=up, mode='bilinear')[0, 0].numpy()
                              if k == int(k) else None)
            I, C = render_fields(x['params'], g, L, chans, dev)
            acquired = k is not None and k == int(k)
            for ci, c in enumerate(cols):
                axx = ax[ri, ci + (ci >= first_ours)]
                if c == 'image':
                    if bright_ref is not None:
                        axx.imshow(bright_ref, cmap='gray', vmin=0, vmax=1)
                    else:
                        axx.imshow(I, cmap='gray', vmin=0, vmax=1)
                elif c in ('DINOv2', VS, VL):
                    if c == VL and k is None:                           # ViTa's own slot for this view
                        v = x['vita']
                        rgb = up_map(f_v(v[f'lax_{view}'].astype(np.float32).reshape(-1, 1025)).reshape(16, 16, 3), lh, lw, up,
                                     int(v[f'li0_{view}']), int(v[f'lj0_{view}']), padded=128)
                        axx.imshow(compose(rgb, bright_ref, np.ones_like(mask)))
                    elif c == 'DINOv2' and k is None and x['dino_lax'] is not None:   # DINOv2 on the real LAX image
                        t_ = x['dino_lax'][f'lax_{view}'].astype(np.float32)
                        rgb = up_map(f_d(t_.reshape(-1, t_.shape[-1])).reshape(16, 16, 3), lh, lw, up)
                        axx.imshow(compose(rgb, bright_ref, np.ones_like(mask)))
                    elif acquired:
                        ki = int(k)
                        if c == 'DINOv2':
                            rgb = up_map(f_d(x['dino'][ki].reshape(-1, x['dino'].shape[-1])).reshape(16, 16, 3), H, W, up)
                        else:
                            v = x['vita'] if c == VL else x['vita_sax']
                            rgb = up_map(f_v(v['feat'][ki].astype(np.float32).reshape(-1, 1025)).reshape(16, 16, 3), H, W, up,
                                         int(v['i0']), int(v['j0']), padded=128)
                        axx.imshow(compose(rgb, bright_ref, mask))
                    else:
                        axx.set_facecolor('#eeeeee')
                        msg = ('no image here\n(no features)' if k is not None else
                               'DINOv2 store: SAX only' if c == 'DINOv2' else 'not an input:\nno features')
                        axx.text(0.5, 0.5, msg, ha='center', va='center', fontsize=8,
                                 color='#666666', transform=axx.transAxes)
                else:
                    li = feat_cols.index(c)
                    axx.imshow(compose(C[..., 3 * li:3 * li + 3], bright_ref if acquired else I, mask, bright_ref))
                if ri == 0:
                    axx.set_title(c if c != 'image' else 'Reference', fontsize=15, fontweight='bold')
                if ci == 0:
                    axx.set_ylabel(name, fontsize=15, fontweight='bold')
                axx.set_xticks([]); axx.set_yticks([])
        # no text in the figure besides the column headers and the row names; what the caption has to say: the first three
        # principal components as colour; brightness = the MR image (DINOv2, ViTa, ours on acquired SAX slices) or the
        # rendered Gaussians (ours on the long-axis planes, over the real LAX image); ours at t = 1, {up}x resolution
        fig.tight_layout()
        p = out / f'pca_render_{chr(ord("A") + n_)}{a.suffix}.png'
        fig.savefig(p, dpi=120); plt.close(fig)
        print('wrote', p, flush=True)


if __name__ == '__main__':
    main()
