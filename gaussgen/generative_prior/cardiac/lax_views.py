"""Render Gaussian sets onto a subject's acquired long-axis (LAX) planes.

The SAX-conditioned prior never sees a LAX image, and neither do its training
targets, so the 2ch / 3ch / 4ch cines are an independent check of what a model
puts *between* the short-axis slices. Per view:

  * the acquired frame (the dataset's image phase), 4D min-max to [-1, 1] as
    the fitter normalises every cine;
  * each LAX pixel mapped into the model's cardiac frame
    (`world = mu * ls @ R + origin` inverted) -- the dataset's SAX affine is
    the scanner affine on TUM, so the planes land where they were acquired;
  * only pixels inside the SAX stack's field of view are scored (elsewhere
    there are no Gaussians to render);
  * rendering through the LAX slice profile: Gaussian PSF with FWHM = slice
    thickness along the plane normal and = pixel size in-plane, analytic for
    Gaussians (Sigma + Sigma_PSF, amplitude sqrt(det Sigma / det(Sigma+PSF)));
  * one least-squares intensity scale/offset per view, because LAX and SAX
    contrast differ by acquisition -- the metrics score structure, not gain.

Breath-hold misalignment between the LAX and SAX acquisitions is NOT corrected,
so absolute numbers carry a small penalty
that is the same for every model.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from ...evaluation.image_metrics import image_metrics, to_unit
from ...evaluation.volume import to_state
from ...gaussian_splatting.model.render import evaluate_knn, knn_indices

VIEWS = ('2ch', '3ch', '4ch')
FWHM = 2.0 * math.sqrt(2.0 * math.log(2.0))


def _load(path, frame):
    import nibabel as nib
    im = nib.load(str(path))
    v = np.asarray(im.dataobj, np.float32)
    lo, hi = float(v.min()), float(v.max())
    img = (v[:, :, 0, frame] - lo) / max(hi - lo, 1e-6) * 2 - 1
    return img, np.asarray(im.affine, np.float64), [float(z) for z in im.header.get_zooms()[:3]]


class LAXPlanes:
    """The scoreable part of one subject's LAX views, in its cardiac frame."""

    def __init__(self, mri_root, sid, frame_info, n_slices, sax_hw, frame_index, device):
        self.views = {}
        A = np.asarray(frame_info['affine'], np.float64); Ainv = np.linalg.inv(A)
        R = np.asarray(frame_info['R'], np.float64); org = np.asarray(frame_info['origin'], np.float64)
        ls = float(frame_info['length_scale_mm'])
        H, W = sax_hw
        for v in VIEWS:
            p = Path(mri_root) / sid / f'la_{v}.nii.gz'
            if not p.exists():
                continue
            img, Al, z = _load(p, frame_index)
            ii, jj = np.meshgrid(np.arange(img.shape[0]), np.arange(img.shape[1]), indexing='ij')
            pts = (Al @ np.stack([ii.ravel(), jj.ravel(), np.zeros(ii.size), np.ones(ii.size)], 0)).T[:, :3]
            ijk = (Ainv @ np.c_[pts, np.ones(len(pts))].T).T[:, :3]
            fov = ((ijk[:, 2] >= -0.5) & (ijk[:, 2] <= n_slices - 0.5) & (ijk[:, 0] >= 0)
                   & (ijk[:, 0] <= H - 1) & (ijk[:, 1] >= 0) & (ijk[:, 1] <= W - 1))
            if fov.sum() < 256:
                continue
            u = (pts[fov] - org) @ R.T / ls                        # world -> cardiac units
            Rl = Al[:3, :3] / np.linalg.norm(Al[:3, :3], axis=0)
            cov_w = Rl @ np.diag([(z[0] / FWHM) ** 2, (z[1] / FWHM) ** 2, (z[2] / FWHM) ** 2]) @ Rl.T
            self.views[v] = {
                'img': img, 'mask': fov.reshape(img.shape),
                'u': torch.tensor(u, dtype=torch.float32, device=device),
                'cov': torch.tensor(R @ cov_w @ R.T / ls ** 2, dtype=torch.float32, device=device),
                'val': img.ravel()[fov].astype(np.float32),
                'k': ijk[fov, 2].astype(np.float32),              # continuous SAX slice index
                'spacing': float(np.linalg.norm(A[:3, 2]))}

    @torch.no_grad()
    def render(self, params, view, device, k=32, chunk=32768, calibrate=True):
        """Render of `params` (K, 12, fitted units) on one plane, as a full 2D
        image (outside the field of view: -1); intensity-calibrated to the LAX
        image unless `calibrate=False` (model units, e.g. for sample spread)."""
        v = self.views[view]
        st = to_state(params, device)
        Sig2 = st['Sigma'] + v['cov']
        w = st['w'] * torch.sqrt(torch.linalg.det(st['Sigma']) / torch.linalg.det(Sig2)).clamp_min(1e-12)
        out = []
        for s in range(0, len(v['u']), chunk):
            q = v['u'][s:s + chunk]
            out.append(evaluate_knn(q, st['x'], Sig2, w, st['feat'], k_neigh=k,
                                    idx=knn_indices(q, st['x'], k))[:, 0])
        pr = torch.cat(out).cpu().numpy().astype(np.float64)
        if not calibrate:
            full = np.full(v['img'].shape, -1.0, np.float32); full[v['mask']] = pr
            return full
        val = v['val'].astype(np.float64)
        a = ((pr - pr.mean()) * (val - val.mean())).mean() / max(((pr - pr.mean()) ** 2).mean(), 1e-8)
        full = np.full(v['img'].shape, -1.0, np.float32)
        full[v['mask']] = (a * (pr - pr.mean()) + val.mean()).astype(np.float32)
        return full

    def acquired(self, view):
        """The acquired image restricted to the scored field of view (-1 outside),
        so a render and its reference differ only where they are compared."""
        v = self.views[view]
        return np.where(v['mask'], v['img'], -1.0).astype(np.float32)

    def score(self, params, device, lpips=True):
        """Per-view metrics vs the acquired image, and the renders (for figures)."""
        res, renders = {}, {}
        for view, v in self.views.items():
            img = self.render(params, view, device)
            renders[view] = img
            res[view] = image_metrics(to_unit(img), to_unit(self.acquired(view)), v['mask'], device=device, lpips=lpips)
        return res, renders


def lax_figure(panel, title=''):
    """panel: {view: {'acquired', 'target', 'generated', 'mask', 'scores': {...}}} -> figure."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    views = list(panel)
    fig, axes = plt.subplots(len(views), 3, figsize=(9, 3 * len(views)), squeeze=False)
    for r, view in enumerate(views):
        p = panel[view]
        ys, xs = np.where(p['mask']); crop = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
        for c, (key, lab) in enumerate((('acquired', f'{view} acquired'), ('target', 'target fit'),
                                         ('generated', 'generated'))):
            ax = axes[r, c]; ax.imshow(p[key][crop], cmap='gray', vmin=-1, vmax=1); ax.axis('off')
            sc = p['scores'].get(key)
            ax.set_title(lab + (f'\nPSNR {sc["psnr"]:.1f}  SSIM {sc["ssim"]:.2f}  LPIPS {sc.get("lpips", float("nan")):.2f}'
                                if sc else ''), fontsize=7)
    if title:
        fig.suptitle(title, fontsize=8)
    fig.tight_layout()
    return fig
