"""
Gaussian tokens: patchification (Sec. 3.2).

"we group pairs of sibling Gaussians into single tokens, halving the sequence
from R^{N x C} to R^{(N/2) x 2C}". Here the groups are consecutive Gaussians in
storage order, so patchify is a reshape; `patch_size = 1` gives one token per
Gaussian.
"""

from __future__ import annotations

import torch


def patchify(x: torch.Tensor, patch_size: int = 1) -> torch.Tensor:
    """(B, N, C) -> (B, N/p, p*C): consecutive Gaussians become one token."""
    B, N, C = x.shape
    if N % patch_size:
        raise ValueError(f'{N} Gaussians is not divisible by patch size {patch_size}')
    return x.reshape(B, N // patch_size, patch_size * C)


def unpatchify(x: torch.Tensor, patch_size: int = 1) -> torch.Tensor:
    """(B, N/p, p*C) -> (B, N, C)."""
    B, M, PC = x.shape
    return x.reshape(B, M * patch_size, PC // patch_size)
