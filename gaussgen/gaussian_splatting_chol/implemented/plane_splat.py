"""
Gaussians splatted onto planes: every Gaussian's exact footprint on a plane and the field at pixels of that plane,
summed over ALL Gaussians. The one implementation of the slice-splatting forward model, shared by the trainer
(train_splat.splat) and the evaluation renderer (render.py: renderer(method='splat'), the default), so a fit is
evaluated with the forward model it was trained with.

A Gaussian -- mean mu, precision P' and amplitude amp as seen through the plane's slice profile (PSF) -- restricted to
the plane x = o + B w (B (3, 2): the two pixel axes in world mm, w: pixel coordinates) is the 2D Gaussian
    peak * exp(-1/2 (w - w0)^T A (w - w0)),   A = B^T P' B,
    w0 = u + h A^-1 B^T P' n,   peak = amp * exp(-1/2 h^2 [n^T P' n - (B^T P' n)^T A^-1 (B^T P' n)])
with u the in-plane pixel coordinates of mu, h its signed distance from the plane along the unit normal n. A pixel is
the sum over the footprints: additive sum_g peak_g c_g exp(..), partition of unity the same divided by
sum_g peak_g exp(..) + 1e-6.

Numerics: mu is decomposed relative to the plane (u, h) -- NOT (o - mu)^T P' (o - mu) - g^T A^-1 g, which cancels
catastrophically in fp32 for a plane origin ~100 mm away (verified against float64). Every contraction is an
elementwise product + sum, no matmul / einsum: the original fitting code sets float32 matmul precision 'high' (TF32,
~1e-3 relative), which put ~0.1 pixel of error into the centres. Everything runs in the inputs' dtype.
"""
from __future__ import annotations

import torch


def inv2(A: torch.Tensor) -> torch.Tensor:
    """Inverse of symmetric 2 x 2 matrices (..., 2, 2), closed form."""
    a, b, d = A[..., 0, 0], A[..., 0, 1], A[..., 1, 1]
    det = a * d - b * b
    return torch.stack([d, -b, -b, a], -1).view(*A.shape[:-2], 2, 2) / det[..., None, None]


def plane_footprints(P2: torch.Tensor, mu: torch.Tensor, B: torch.Tensor, origins: torch.Tensor,
                     amp: torch.Tensor | None = None):
    """Footprints of G Gaussians -- precisions P2 (G, 3, 3) and amplitudes amp (G,) (None: 1) as seen through the
    slice profile, means mu (G, 3) world mm -- on n parallel planes x = origins[k] + B w (origins (n, 3), B (3, 2)
    world mm per pixel): centres w0 (n, G, 2) in pixel coordinates, peaks (n, G) and the entries a, b, d (G,) of the
    2D precisions A = B^T P' B (the same on every plane sharing B)."""
    nrm = torch.linalg.cross(B[:, 0], B[:, 1])
    nrm = nrm / nrm.norm()
    BtB = (B[:, :, None] * B[:, None, :]).sum(0)                                # (2, 2)
    Bpinv = (inv2(BtB)[:, :, None] * B.T[None, :, :]).sum(1)                   # (2, 3): (B^T B)^-1 B^T
    rel = mu[None] - origins[:, None, :]                                        # (n, G, 3)
    u = (rel[..., :, None] * Bpinv.T).sum(-2)                                   # (n, G, 2)
    h = (rel * nrm).sum(-1)                                                     # (n, G)
    PB = (P2[:, :, :, None] * B[None, None, :, :]).sum(2)                       # (G, 3, 2) = P' B
    A2 = (B[None, :, :, None] * PB[:, :, None, :]).sum(1)                       # (G, 2, 2)
    e = (PB * nrm[None, :, None]).sum(1)                                        # (G, 2) = B^T P' n
    Ainv_e = (inv2(A2) * e[:, None, :]).sum(-1)
    nPn = ((P2 * nrm[None, :, None]).sum(1) * nrm).sum(-1)
    schur = (nPn - (e * Ainv_e).sum(-1)).clamp_min(0)                           # 1 / (n^T Sigma' n)
    w0 = u + h[..., None] * Ainv_e[None]                                        # (n, G, 2)
    peak = torch.exp(-0.5 * h * h * schur[None])                                # (n, G)
    if amp is not None:
        peak = peak * amp[None]
    return w0, peak, A2[:, 0, 0], A2[:, 0, 1], A2[:, 1, 1]


def footprint_sum(w: torch.Tensor, w0: torch.Tensor, peak: torch.Tensor, a: torch.Tensor, b: torch.Tensor,
                  d: torch.Tensor, c: torch.Tensor, additive: bool) -> torch.Tensor:
    """The field at pixels w (n, m, 2) of n planes: (n, m), the sum over the footprints w0 (n, G, 2), peak (n, G),
    2D precision entries a, b, d and intensities c (each (n, G), or (1, G) when shared by the planes)."""
    dx = w[:, :, None, 0] - w0[:, None, :, 0]                                   # (n, m, G)
    dy = w[:, :, None, 1] - w0[:, None, :, 1]
    q = a[:, None] * dx * dx + 2 * b[:, None] * dx * dy + d[:, None] * dy * dy
    ex = torch.exp(-0.5 * q)
    # intensities folded into the peaks first: the same sums, and it avoids an Inductor (torch 2.11) assertion
    # ("1024 v.s. 2048") in the backward of (peak * exp) * c for additive at 1024 Gaussians x 2048 pixels
    num = ((peak * c)[:, None, :] * ex).sum(-1)
    if additive:
        return num
    return num / ((peak[:, None, :] * ex).sum(-1) + 1e-6)
