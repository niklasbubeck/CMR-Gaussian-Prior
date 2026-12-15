"""
The SAX slice profile as a Gaussian point-spread function.

An acquired voxel is not a point sample: it averages the field over the slab
(8 mm thick in UKBB, 10 mm apart) and over its pixel. Modelled as a Gaussian
PSF -- FWHM = slice thickness along the slice normal, FWHM = one pixel in-plane
-- the field a Gaussian primitive produces at a voxel is the primitive convolved
with the PSF, which is again a Gaussian:

    Sigma' = Sigma + Sigma_PSF,   w' = w * sqrt(det Sigma / det Sigma')

The amplitude factor keeps the integral of the primitive fixed, so the blurred
Gaussian has the same mass as the sharp one. For an additive mixture this is
the exact forward model; for the normalised mixture it is applied to the
weights the same way (`fitting/fitter.py`, `evaluation/volume.py`).
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

FWHM_PER_SIGMA = 2.0 * np.sqrt(2.0 * np.log(2.0))


def psf_covariance(affine: np.ndarray, R: np.ndarray, length_scale_mm: float = 1.0,
                   thickness_mm: float = 8.0) -> np.ndarray:
    """(3, 3) PSF covariance in a subject's fitting frame.

    Args:
        affine: (4, 4) voxel -> world (mm) of the SAX stack; its columns give the
                pixel axes and the slice normal.
        R:      (3, 3) world -> fitting-frame rotation (rows = frame axes).
        length_scale_mm: unit of the fitting frame (60 for the normalised cardiac
                coordinates, 1 for millimetres).
        thickness_mm: acquired slice thickness (not the slice spacing).
    """
    A = np.asarray(affine, np.float64)
    zooms = np.linalg.norm(A[:3, :3], axis=0)
    Q = A[:3, :3] / zooms                                   # unit pixel / normal axes in world
    D = np.diag([(zooms[0] / FWHM_PER_SIGMA) ** 2, (zooms[1] / FWHM_PER_SIGMA) ** 2,
                 (thickness_mm / FWHM_PER_SIGMA) ** 2])
    R = np.asarray(R, np.float64)
    return R @ Q @ D @ Q.T @ R.T / length_scale_mm ** 2


def det3(M: Tensor) -> Tensor:
    """(..., 3, 3) -> (...,) determinant in closed form (no runtime-compiled reduction kernel)."""
    a, b, c = M[..., 0, 0], M[..., 0, 1], M[..., 0, 2]
    d, e, f = M[..., 1, 0], M[..., 1, 1], M[..., 1, 2]
    g, h, i = M[..., 2, 0], M[..., 2, 1], M[..., 2, 2]
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)



def inv3(M: Tensor) -> Tensor:
    """(..., 3, 3) -> inverse in closed form (adjugate / determinant)."""
    a, b, c = M[..., 0, 0], M[..., 0, 1], M[..., 0, 2]
    d, e, f = M[..., 1, 0], M[..., 1, 1], M[..., 1, 2]
    g, h, i = M[..., 2, 0], M[..., 2, 1], M[..., 2, 2]
    adj = torch.stack([e * i - f * h, c * h - b * i, b * f - c * e,
                       f * g - d * i, a * i - c * g, c * d - a * f,
                       d * h - e * g, b * g - a * h, a * e - b * d], -1).reshape(M.shape)
    return adj / det3(M)[..., None, None]

def blur(Sigma: Tensor, w: Tensor, psf: Tensor) -> tuple[Tensor, Tensor]:
    """(K, 3, 3) covariances, (K,) weights -> the primitives as the scanner sees them."""
    Sigma2 = Sigma + psf.to(Sigma.dtype)
    ratio = det3(Sigma) / det3(Sigma2)
    return Sigma2, w * torch.sqrt(ratio.clamp_min(1e-12))
