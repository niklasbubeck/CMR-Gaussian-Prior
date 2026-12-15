"""
3D rotary position encoding for the FRG denoiser (ablation d).

The denoiser itself is position-free by design (see dit.py): a Gaussian token
carries its position only as two of its input channels, and an image token
only through the geometry baked into its features. Attention therefore has to
*learn* that a Gaussian should look at the image patches near it. RoPE makes
that geometric: queries and keys are rotated by an angle proportional to their
3D position, so the q.k score between two tokens depends on their *relative*
position p_j - p_i.

What gets a position
  Gaussian tokens   the mean of the (denormalised) noisy means of the
                    Gaussians packed into the token -- where the sample
                    currently puts them.
  image tokens      the exact 3D centre of their patch in the cardiac frame,
                    from the slice geometry.
  registers         position 0 = no rotation. They carry global information,
                    and a location would be a false claim. (Their scores
                    against rotated tokens then depend on the other token's
                    absolute position; that is the usual accepted cost.)

Scaled by t
  The angle is t * omega * p (t = 1 is data). At pure noise the Gaussian
  positions are noise, so the encoding is switched off there and fades in as
  the sample sharpens. Since both sides are scaled by the same t the score
  still depends only on t * (p_j - p_i).

Part of each head
  Only the first `dims` of each head's `head_dim` channels are rotated (48 of
  64 by default), split evenly over the three axes, so every head keeps a
  rotation-free subspace in which it can still attend by content alone.
  Wavelengths are geometric between `min_wavelength_mm` and
  `max_wavelength_mm` (5 mm .. 300 mm: from a fraction of the slice spacing to
  the whole field of view).
"""

from __future__ import annotations

import math

import torch


def rope_omega(dims: int, min_wavelength_mm: float, max_wavelength_mm: float,
               device=None) -> torch.Tensor:
    """Angular frequencies (rad / mm), shape (dims // 6,), one set per axis."""
    if dims % 6:
        raise ValueError(f'rope dims must be a multiple of 6 (3 axes x pairs), got {dims}')
    n = dims // 6
    lam = torch.logspace(math.log10(min_wavelength_mm), math.log10(max_wavelength_mm),
                         n, device=device, dtype=torch.float64)
    return (2 * math.pi / lam).float()


def rope_tables(pos_mm: torch.Tensor, scale: torch.Tensor, omega: torch.Tensor):
    """cos / sin tables for `apply_rope`.

    Args:
        pos_mm: (B, L, 3) token positions in mm.
        scale:  (B,) per-sample angle scale (t, or ones).
        omega:  (n,) angular frequencies from `rope_omega`.
    Returns:
        cos, sin: (B, 1, L, 3n) float32, broadcast over heads.
    """
    ang = pos_mm.float()[..., None] * omega.float()          # (B, L, 3, n)
    ang = ang.flatten(2) * scale.float()[:, None, None]      # (B, L, 3n)
    return ang.cos()[:, None], ang.sin()[:, None]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate the first 2 * cos.shape[-1] channels of each head of x.

    x: (B, H, L, Dh). Pairs are (x[..., k], x[..., k + half]) -- the
    "rotate-half" layout -- within the rotated block; the remaining channels
    pass through. Computed in float32, returned in x's dtype.
    """
    half = cos.shape[-1]
    xr, rest = x[..., :2 * half].float(), x[..., 2 * half:]
    x1, x2 = xr[..., :half], xr[..., half:]
    rot = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return torch.cat([rot.to(x.dtype), rest], dim=-1)
