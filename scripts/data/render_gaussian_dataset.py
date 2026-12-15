"""Figures of a Gaussian dataset (scripts/data/build_gaussian_dataset.py: <dataset>/<eid>/gaussians.npz + meta.json,
index.csv): <dataset>/figures/ by default.

    python scripts/data/render_gaussian_dataset.py --dataset data/worldspace_preprocess/mean_psf_gaussians_k1024

  sax_slices.png   per subject (best, median, worst PSNR, + --extra): basal / mid / apical slice, acquired | rendered
                   through the forward model | |error| (inside the region); the SAX_region outline in yellow
  long_axis.png    per subject a world-space cut through the LV long axis (plane y = LV centroid y): the acquired
                   stack resliced (nearest neighbour), and the Gaussians rendered continuously at 1 mm without PSF

Rendering: the fit's own mixture, every Gaussian splatted onto each plane (the SAX slices; the long-axis cut) --
gaussgen.gaussian_splatting_chol.implemented.render.splat_pixels, the slice-splatting trainer's forward model --,
normalised (mean) or summed (additive), precision and amplitude through the stored PSF on the SAX slices. render()
(the K nearest Gaussians per point) is the LEGACY renderer. The data is only read.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

SURFACE, TEXT, TEXT2 = '#fcfcfb', '#0b0b0b', '#52514e'
plt.rcParams.update({'figure.facecolor': SURFACE, 'savefig.facecolor': SURFACE, 'text.color': TEXT,
                     'axes.labelcolor': TEXT2, 'font.size': 9})


@torch.no_grad()
def render(z, q: np.ndarray, K: int, psf: bool, additive: bool, dev='cuda') -> np.ndarray:
    """LEGACY: the mixture at world points q (M, 3) from each point's K nearest Gaussians (render.py's knn method),
    through the stored SAX PSF covariance when psf. Truncated: use render_stack / render_plane (all Gaussians)."""
    from gaussgen.gaussian_splatting_chol.implemented.render import GaussianSet
    gs = GaussianSet.from_cholesky(np.asarray(z['mus']), np.asarray(z['L']), np.asarray(z['intensities']),
                                   additive, dev)
    cov = torch.as_tensor(np.asarray(z['psf_cov']), dtype=torch.float32, device=dev) if psf else None
    x = torch.as_tensor(np.asarray(q), dtype=torch.float32, device=dev)
    return gs.render_points(x, cov, K)[:, 0].cpu().numpy()


@torch.no_grad()
def render_plane(z, origin, B, shape: tuple[int, int], psf_cov, additive: bool, dev='cuda') -> np.ndarray:
    """The mixture of a gaussians.npz z on the pixel grid (shape) of the plane x = origin + B (i, j) (origin (3,),
    B (3, 2) world mm per pixel), every Gaussian splatted (render.splat_pixels), through psf_cov ((3, 3) world mm;
    None: point samples): (X, Y)."""
    from gaussgen.gaussian_splatting_chol.implemented.render import splat_pixels
    X, Y = shape
    ij = torch.stack(torch.meshgrid(torch.arange(X, device=dev), torch.arange(Y, device=dev), indexing='ij'),
                     -1).reshape(-1, 2).float()
    f = torch.as_tensor(np.asarray(z['intensities']), dtype=torch.float32, device=dev)
    out = splat_pixels(torch.as_tensor(np.asarray(z['mus']), dtype=torch.float64, device=dev),
                       torch.as_tensor(np.asarray(z['L']), dtype=torch.float64, device=dev),
                       f[:, None] if f.ndim == 1 else f, ij,
                       torch.as_tensor(np.asarray(B), dtype=torch.float64, device=dev),
                       torch.as_tensor(np.asarray(origin), dtype=torch.float64, device=dev),
                       None if psf_cov is None else torch.as_tensor(np.asarray(psf_cov), dtype=torch.float64),
                       additive)
    return out[:, 0].reshape(X, Y).cpu().numpy()


def render_stack(z, affine: np.ndarray, shape: tuple[int, int, int], psf: bool, additive: bool,
                 dev='cuda') -> np.ndarray:
    """The fit at every voxel of its SAX stack (X, Y, S): each slice the plane of its affine, every Gaussian
    splatted (the slice-splatting trainer's forward model), through the stored SAX PSF covariance when psf."""
    A = np.asarray(affine, dtype=np.float64)
    X, Y, S = shape
    cov = np.asarray(z['psf_cov']) if psf else None
    return np.stack([render_plane(z, A[:3, 2] * k + A[:3, 3], A[:3, :2], (X, Y), cov, additive, dev)
                     for k in range(S)], -1)


def load(root: Path, sid: str, frame: int):
    im = nib.load(root / sid / 'SAX.nii.gz')
    vol = np.asarray(im.dataobj[..., frame] if im.ndim == 4 else im.dataobj, dtype=np.float32) / 255.0
    reg = np.asarray(nib.load(root / sid / 'SAX_region.nii.gz').dataobj) > 0
    return vol, reg, im.affine


def outline(ax, mask):
    ax.contour(mask.T.astype(float), levels=[0.5], colors='#eda100', linewidths=0.6)


def sax_slices(rows, ds, root, cfg, path):
    b = cfg['builder']
    fig, axes = plt.subplots(len(rows), 9, figsize=(15.5, 1.95 * len(rows) + 0.6), squeeze=False)
    for r, (sid, tag) in enumerate(rows):
        z = np.load(ds / sid / 'gaussians.npz')
        vol, reg, A = load(root, sid, b['frame'])
        X, Y, S = vol.shape
        pred = render_stack(z, A, (X, Y, S), b['psf'], b['render'] == 'additive')
        for c, (k, name) in enumerate([(1, 'basal'), (S // 2, 'mid'), (S - 2, 'apical')]):
            err = np.abs(pred[..., k] - vol[..., k])
            if b['use_region']:
                err = np.where(reg[..., k], err, np.nan)                    # the fit never saw outside
            for j, (img, kw) in enumerate([(vol[..., k], dict(cmap='gray', vmin=0, vmax=1)),
                                           (pred[..., k], dict(cmap='gray', vmin=0, vmax=1)),
                                           (err, dict(cmap='magma', vmin=0, vmax=0.3))]):
                ax = axes[r, 3 * c + j]
                ax.imshow(img.T, origin='lower', interpolation='nearest', **kw)
                if j < 2 and b['use_region']:
                    outline(ax, reg[..., k])
                ax.set_xticks([]); ax.set_yticks([])
                for s in ax.spines.values():
                    s.set_visible(False)
                if r == 0:
                    ax.set_title(f"{name} (slice {k}) · {['acquired', 'rendered', '|error|'][j]}", fontsize=8.5,
                                 color=TEXT2)
        psnr = json.loads((ds / sid / 'meta.json').read_text())['metrics']['region']['psnr']
        axes[r, 0].set_ylabel(f"{sid}\n{tag}, {psnr:.2f} dB", fontsize=9, color=TEXT)
    fig.suptitle(f"{ds.name}: acquired SAX vs the fitted Gaussians through the forward model "
                 f"(N = {b['K']} Gaussians, all splatted, {b['render']}, {'PSF' if b['psf'] else 'no PSF'}; "
                 f"PSNR and error inside the region; error scale 0-0.3)", x=0.01, ha='left', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def long_axis(rows, ds, root, cfg, path, step=1.0):
    b = cfg['builder']
    fig, axes = plt.subplots(len(rows), 2, figsize=(8.4, 3.1 * len(rows) + 0.5), squeeze=False)
    for r, (sid, tag) in enumerate(rows):
        z = np.load(ds / sid / 'gaussians.npz')
        vol, reg, A = load(root, sid, b['frame'])
        seg = np.asarray(nib.load(root / sid / 'SAX_seg.nii.gz').dataobj)
        seg = seg[..., b['frame']] if seg.ndim == 4 else seg
        lv = np.argwhere(seg == 1)
        y0 = float((lv @ A[:3, :3].T + A[:3, 3])[:, 1].mean()) if len(lv) else 0.0
        xs, zs = np.arange(-90, 90 + step, step), np.arange(-50, 80 + step, step)
        Xg, Zg = np.meshgrid(xs, zs, indexing='ij')
        q = np.stack([Xg, np.full_like(Xg, y0), Zg], -1).reshape(-1, 3)
        ijk = np.rint((q - A[:3, 3]) @ np.linalg.inv(A[:3, :3]).T).astype(int)
        ok = np.all((ijk >= 0) & (ijk < np.array(vol.shape)), 1)
        acq = np.full(len(q), np.nan); acq[ok] = vol[ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]]
        # the cut as a plane: pixel (i, j) = (xs[i], y0, zs[j]), q's order (meshgrid 'ij')
        sharp = render_plane(z, (xs[0], y0, zs[0]), [[step, 0.0], [0.0, 0.0], [0.0, step]], (len(xs), len(zs)),
                             None, b['render'] == 'additive').reshape(-1)
        inside = np.zeros(len(q), bool); inside[ok] = reg[ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]]
        sharp[~inside] = np.nan                                     # only where the fit had data
        ext = (xs[0], xs[-1], zs[-1], zs[0])                        # base (z < 0) at the top
        for j, (img, t) in enumerate([(acq, 'acquired stack, resliced'), (sharp, 'Gaussians, 1 mm, no PSF')]):
            ax = axes[r, j]
            ax.imshow(img.reshape(len(xs), len(zs)).T, cmap='gray', vmin=0, vmax=1, extent=ext, aspect='equal',
                      interpolation='nearest')
            ax.set_facecolor('#000000')
            ax.set_title(f'{sid} ({tag}) · {t}', fontsize=8.5, color=TEXT2, loc='left')
            ax.set_xlabel('x (mm), LV → RV'); ax.set_ylabel('z (mm), base → apex' if j == 0 else '')
    fig.suptitle(f'{ds.name}: long-axis cut through the LV (y = LV centroid), world space', x=0.01, ha='left',
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', required=True)
    p.add_argument('--root', default=None, help='the source data (default: config.json source)')
    p.add_argument('--out', default=None, help='default: <dataset>/figures')
    p.add_argument('--extra', nargs='*', default=[], help='more subject ids to show')
    a = p.parse_args()
    ds = Path(a.dataset)
    cfg = json.loads((ds / 'config.json').read_text())
    root = Path(a.root or cfg['source'])
    idx = pd.read_csv(ds / 'index.csv', dtype={'subject': str}).sort_values('psnr_region')
    rows = [(idx.subject.iloc[-1], 'best'), (idx.subject.iloc[len(idx) // 2], 'median'), (idx.subject.iloc[0], 'worst')]
    rows += [(s, 'extra') for s in a.extra]
    out = Path(a.out) if a.out else ds / 'figures'
    out.mkdir(parents=True, exist_ok=True)
    sax_slices(rows, ds, root, cfg, out / 'sax_slices.png')
    long_axis(rows, ds, root, cfg, out / 'long_axis.png')
    print(f'figures in {out}')
