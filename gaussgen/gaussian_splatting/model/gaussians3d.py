"""
The 3D Gaussian primitive set.

A subject is a bag of K anisotropic Gaussians in the cardiac frame, each
carrying a position, a shape, a mixture weight and an appearance:

    mu      (K, 3)   centre, in normalised cardiac coordinates
    log_s   (K, 3)   log anisotropic scale
    quat    (K, 4)   orientation (w, x, y, z), normalised on use
    logit_w (K,)     mixture weight, through a sigmoid
    feat    (K, C)   appearance; C = 1 for magnitude MR intensity

    Sigma = R diag(exp(log_s))^2 R^T

Twelve channels per primitive at C = 1.

This is the *static* representation: one cardiac phase, no time axis. Motion
lives in `gaussians4d.py`, which models space and time jointly rather than
deforming this set.

Cardiac frame convention: +z is the long axis (base -> apex), (x, y) the
short-axis plane, +x toward the RV. `data/frame.py` fits it, and it is
load-bearing -- every downstream geometric quantity assumes it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor


def quat_to_rotmat(q: Tensor) -> Tensor:
    """(..., 4) quaternion (w, x, y, z), unnormalised -> (..., 3, 3)."""
    q = q / (q.norm(dim=-1, keepdim=True) + 1e-8)
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], dim=-1).reshape(*q.shape[:-1], 3, 3)


@dataclass
class Gaussian3DConfig:
    n_primitives: int = 20_000
    n_channels: int = 1             # 1 = magnitude MR intensity
    init_scale_mm: float = 3.0
    length_scale_mm: float = 60.0   # normalisation for canonical coordinates


class Gaussian3D(nn.Module):
    """K anisotropic Gaussians describing one cardiac phase."""

    def __init__(self, cfg: Gaussian3DConfig):
        super().__init__()
        self.cfg = cfg
        K, C = cfg.n_primitives, cfg.n_channels

        self.mu = nn.Parameter(torch.randn(K, 3) * 0.3)
        self.log_s = nn.Parameter(
            torch.full((K, 3), math.log(cfg.init_scale_mm / cfg.length_scale_mm)))
        quat = torch.zeros(K, 4)
        quat[:, 0] = 1.0
        self.quat = nn.Parameter(quat)
        self.logit_w = nn.Parameter(torch.zeros(K))
        self.feat = nn.Parameter(torch.zeros(K, C))

    # ------------------------------------------------------------- shape --
    def covariance(self) -> Tensor:
        """(K, 3, 3) Sigma = R diag(exp(log_s))^2 R^T."""
        R = quat_to_rotmat(self.quat)
        S = torch.exp(self.log_s)
        return R @ torch.diag_embed(S ** 2) @ R.transpose(-1, -2)

    def state(self) -> dict[str, Tensor]:
        """The tensors `render.evaluate_knn` consumes."""
        return {'x': self.mu, 'Sigma': self.covariance(),
                'w': torch.sigmoid(self.logit_w), 'feat': self.feat}

    # ------------------------------------------------------------ render --
    def evaluate(self, query: Tensor, eps: float = 1e-8) -> Tensor:
        """Normalised Gaussian-mixture intensity at query points.

        Nadaraya-Watson (partition of unity), not alpha compositing -- there is
        no ray here, and normalisation keeps intensity scale-consistent where
        primitive density varies.

        Dense over all K, so only for small sets; `render.evaluate_knn`
        restricts each query to its nearest primitives and is what the fitters
        actually call.
        """
        st = self.state()
        x, Sigma, w, feat = st['x'], st['Sigma'], st['w'], st['feat']

        L = torch.linalg.cholesky(
            Sigma + eps * torch.eye(3, device=x.device, dtype=x.dtype))
        diff = query[:, None, :] - x[None, :, :]
        sol = torch.linalg.solve_triangular(
            L[None].expand(query.shape[0], -1, -1, -1), diff[..., None], upper=False)
        maha = (sol[..., 0] ** 2).sum(-1)

        g = w[None, :] * torch.exp(-0.5 * maha)
        return (g @ feat) / (g.sum(-1, keepdim=True) + eps)

    def per_primitive_names(self) -> tuple[str, ...]:
        """Parameters whose leading axis is the primitive index.

        The densifier relocates and duplicates primitives by indexing these,
        so a subclass that adds per-primitive state (trajectory coefficients,
        say) must extend this or that state is silently left behind.
        """
        return ('mu', 'log_s', 'quat', 'logit_w', 'feat')

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


# --------------------------------------------------------------------------- #
if __name__ == '__main__':
    torch.manual_seed(0)
    m = Gaussian3D(Gaussian3DConfig(n_primitives=2000))
    print(f'primitives : {m.mu.shape[0]}')
    print(f'parameters : {m.n_parameters():,}  '
          f'({m.n_parameters() // m.mu.shape[0]} per primitive)')
    st = m.state()
    print(f"Sigma      : {tuple(st['Sigma'].shape)}  "
          f"symmetric {torch.allclose(st['Sigma'], st['Sigma'].transpose(-1, -2))}")
    ev = torch.linalg.eigvalsh(st['Sigma'])
    print(f'eigenvalues: all positive {bool((ev > 0).all())}')
    print(f'evaluate   : {tuple(m.evaluate(torch.randn(64, 3) * 0.3).shape)}')
