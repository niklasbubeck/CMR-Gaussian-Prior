"""
Rendering a primitive set back onto a subject's voxel grid, and scoring it.

Every tier compares *volumes*, not parameters. A primitive set is rendered at
the voxel centres of the reference volume through the same normalised-mixture
evaluator used to fit it, so a score is what the representation actually
reproduces rather than how close its parameters happen to be.

Why parameter-space metrics are not enough
------------------------------------------
Chamfer and per-channel MAE on the (K, 12) array answer "did anything move",
and the earlier training script says so in its own docstring. They cannot
distinguish a set that renders as a heart from one that renders as a blur with
the same parameter statistics, and they carry no units a clinician can read.
"""

from __future__ import annotations

import time
from contextlib import contextmanager

import numpy as np
import torch

from ..gaussian_splatting.model.psf import blur, psf_covariance
from ..gaussian_splatting.model.render import evaluate_knn, scatter_to_volume

SLICES = {'mu': slice(0, 3), 'log_s': slice(3, 6), 'quat': slice(6, 10),
          'logit_w': slice(10, 11), 'feat': slice(11, 12)}


@contextmanager
def timed(store: dict, key: str, device=None):
    """Wall-clock seconds into `store[key]`, synchronising CUDA first.

    Without the synchronise, a GPU section times as near-zero because the work
    is still queued when the clock is read -- which would make the amortisation
    claim look far better than it is.
    """
    if device is not None and torch.device(device).type == 'cuda':
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    try:
        yield
    finally:
        if device is not None and torch.device(device).type == 'cuda':
            torch.cuda.synchronize()
        store[key] = time.perf_counter() - t0


def to_state(params, device) -> dict[str, torch.Tensor]:
    """(K, 12) fitted parameters -> the tensors `evaluate_knn` consumes."""
    from ..gaussian_splatting.model.gaussians3d import quat_to_rotmat
    p = torch.as_tensor(np.asarray(params), dtype=torch.float32, device=device)
    q = p[:, SLICES['quat']]
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    R = quat_to_rotmat(q)
    s = torch.exp(p[:, SLICES['log_s']]).clamp(1e-4, 1.0)
    return {'x': p[:, SLICES['mu']],
            'Sigma': R @ torch.diag_embed(s ** 2) @ R.transpose(-1, -2),
            'w': torch.sigmoid(p[:, SLICES['logit_w']]).squeeze(-1),
            'feat': p[:, SLICES['feat']]}


@torch.no_grad()
def psf_cov(subject, length_scale_mm: float, device, thickness_mm: float = 8.0) -> torch.Tensor:
    """Slice-profile covariance in the subject's cardiac frame (gaussian_splatting/model/psf.py)."""
    return torch.tensor(psf_covariance(subject.affine, subject.R, length_scale_mm, thickness_mm),
                        dtype=torch.float32, device=device)


def render_to_grid(params, subject, length_scale_mm: float, device,
                   k_neigh: int = 32, chunk: int = 32768,
                   fill: float = -1.0, psf: bool = False) -> np.ndarray:
    """Render a primitive set at the voxel centres of `subject`.

    Args:
        params:  (K, 12) fitted parameters, in *fitted* units (not standardised).
        subject: a `gaussian_splatting.data.loading.Subject`, which supplies the
                 grid, the affine and the cardiac frame.

    Returns:
        (X, Y, Z) float32 on the subject's own grid, directly comparable with
        `subject.intensity`.
    """
    coords, _, ijk = subject.volume_points(length_scale_mm, device=device)
    st = to_state(params, device)
    Sig, w = st['Sigma'], st['w']
    if psf:                       # what the scanner measures: the field blurred by the slice profile
        Sig, w = blur(Sig, w, psf_cov(subject, length_scale_mm, device))
    out = []
    for s in range(0, coords.shape[0], chunk):
        out.append(evaluate_knn(coords[s:s + chunk], st['x'], Sig,
                                w, st['feat'], k_neigh=k_neigh)[:, 0])
    vol = scatter_to_volume(torch.cat(out), ijk, subject.intensity.shape, fill=fill)
    return vol.cpu().numpy().astype(np.float32)


# --------------------------------------------------------------------------- #
# Scores: the repository's shared metrics (cardiac_eval.metrics: [0, 1] intensities, the region of `mask` for the
# pixel-wise errors, whole volumes blacked out outside it for SSIM).
# --------------------------------------------------------------------------- #

from cardiac_eval.metrics import volume_scores  # noqa: E402,F401
