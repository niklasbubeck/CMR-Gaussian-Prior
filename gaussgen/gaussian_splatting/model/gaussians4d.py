"""
The 4D space-time Gaussian primitive set.

A primitive is a Gaussian blob in (x, y, z, t) rather than a 3D Gaussian that
moves. Rendering a phase is *conditioning* on time, which yields an ordinary 3D
Gaussian and therefore drops straight into `render.evaluate_knn`.

    mean4    (K, 4)   centre in (x, y, z, t)
    log_s4   (K, 4)   log scale along the four principal axes
    rotor    (K, 8)   4D rotation, as a pair of unit quaternions
    logit_w  (K,)     mixture weight
    feat     (K, C)   appearance, constant over the primitive's lifetime

Eighteen channels at C = 1, against twelve for `Gaussian3D`.

Conditioning on time
--------------------
With Sigma partitioned about the time axis,

    Sigma = [[A, b], [b^T, c]]      A (3,3), b (3,1), c scalar
    mean4 = [mu_x, mu_t]

the conditional 3D Gaussian at time t is

    mu(t)    = mu_x + (b / c) (t - mu_t)          <- LINEAR in t
    Sigma(t) = A - b b^T / c                      <- CONSTANT in t
    w(t)     = w * exp(-(t - mu_t)^2 / 2c)        <- the temporal envelope

Two consequences worth being explicit about, because they bound what this
representation can do:

* **Each primitive moves in a straight line at constant velocity.** Curved
  trajectories are represented by handing successive stretches of the cycle to
  different primitives, not by any one primitive turning.
* **Each primitive has a finite lifetime**, the width of the marginal in t. It
  fades in and out. So a primitive is *not* a material point followed through
  the cycle, and there is no inter-phase correspondence to read off. That is the
  deliberate trade: correspondence was given up for a representation that costs
  18 channels instead of 144 and needs no deformation field.

The weight envelope drops the Gaussian normalising constant in c, because
`evaluate_knn` is a normalised mixture and any factor shared across a primitive's
weight cancels. Only relative weights matter.

4D rotation
-----------
Every element of SO(4) factors as v -> q_l v q_r for unit quaternions q_l, q_r
(the isoclinic decomposition), so a 4D rotation is eight numbers and the matrix
is a product of left- and right-multiplication matrices. This is the rotor
parameterisation of 4D-Rotor Gaussian Splatting (Duan et al., SIGGRAPH 2024);
the first quaternion carries the spatial rotation and the second the
spatio-temporal part, which is what encodes velocity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor

TIME_AXIS = 3


def _quat_left_matrix(q: Tensor) -> Tensor:
    """(..., 4) -> (..., 4, 4) matrix L with L @ v = q * v."""
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        w, -x, -y, -z,
        x, w, -z, y,
        y, z, w, -x,
        z, -y, x, w,
    ], dim=-1).reshape(*q.shape[:-1], 4, 4)


def _quat_right_matrix(q: Tensor) -> Tensor:
    """(..., 4) -> (..., 4, 4) matrix R with R @ v = v * q."""
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        w, -x, -y, -z,
        x, w, z, -y,
        y, -z, w, x,
        z, y, -x, w,
    ], dim=-1).reshape(*q.shape[:-1], 4, 4)


def rotor_to_rotmat4(rotor: Tensor) -> Tensor:
    """(..., 8) rotor -> (..., 4, 4) rotation in SO(4).

    The two halves are normalised independently, so any value in R^8 decodes to
    a valid rotation -- which matters for a generative model, since it can never
    emit an invalid one.
    """
    ql, qr = rotor[..., :4], rotor[..., 4:]
    ql = ql / (ql.norm(dim=-1, keepdim=True) + 1e-8)
    qr = qr / (qr.norm(dim=-1, keepdim=True) + 1e-8)
    return _quat_left_matrix(ql) @ _quat_right_matrix(qr)


@dataclass
class Gaussian4DConfig:
    n_primitives: int = 20_000
    n_channels: int = 1
    init_scale_mm: float = 3.0
    length_scale_mm: float = 60.0
    # Initial temporal extent as a fraction of the cycle. At 0.25 a primitive
    # covers about a quarter of the cycle, so roughly four cover it end to end;
    # too wide and the straight-line trajectory cannot follow the myocardium,
    # too narrow and primitives stop overlapping and the render flickers.
    init_extent_t: float = 0.25


class Gaussian4D(nn.Module):
    """K anisotropic Gaussians in space-time."""

    def __init__(self, cfg: Gaussian4DConfig):
        super().__init__()
        self.cfg = cfg
        K, C = cfg.n_primitives, cfg.n_channels

        mean4 = torch.randn(K, 4) * 0.3
        mean4[:, TIME_AXIS] = torch.rand(K)          # spread over the cycle
        self.mean4 = nn.Parameter(mean4)

        s_xyz = math.log(cfg.init_scale_mm / cfg.length_scale_mm)
        log_s4 = torch.full((K, 4), s_xyz)
        log_s4[:, TIME_AXIS] = math.log(cfg.init_extent_t)
        self.log_s4 = nn.Parameter(log_s4)

        rotor = torch.zeros(K, 8)                    # identity: (1,0,0,0)x2
        rotor[:, 0] = 1.0
        rotor[:, 4] = 1.0
        self.rotor = nn.Parameter(rotor)

        self.logit_w = nn.Parameter(torch.zeros(K))
        self.feat = nn.Parameter(torch.zeros(K, C))

    # ------------------------------------------------------------- shape --
    def covariance4(self) -> Tensor:
        """(K, 4, 4) Sigma = M diag(exp(log_s4))^2 M^T, M in SO(4)."""
        M = rotor_to_rotmat4(self.rotor)
        S = torch.exp(self.log_s4)
        return M @ torch.diag_embed(S ** 2) @ M.transpose(-1, -2)

    # -------------------------------------------------------------- slice --
    def slice_at(self, t: Tensor | float, eps: float = 1e-8) -> dict[str, Tensor]:
        """Condition on time; returns an ordinary 3D Gaussian set.

        Args:
            t: scalar normalised cycle time in [0, 1).

        Returns:
            dict of x (K, 3), Sigma (K, 3, 3), w (K,), feat (K, C) -- exactly
            what `render.evaluate_knn` expects.
        """
        Sigma4 = self.covariance4()
        A = Sigma4[:, :3, :3]                            # (K, 3, 3)
        b = Sigma4[:, :3, TIME_AXIS]                     # (K, 3)
        c = Sigma4[:, TIME_AXIS, TIME_AXIS].clamp_min(eps)   # (K,)

        t = torch.as_tensor(t, device=b.device, dtype=b.dtype).reshape(())
        dt = t - self.mean4[:, TIME_AXIS]                 # (K,)

        x = self.mean4[:, :3] + b * (dt / c)[:, None]
        Sigma = A - (b[:, :, None] * b[:, None, :]) / c[:, None, None]
        w = torch.sigmoid(self.logit_w) * torch.exp(-0.5 * dt ** 2 / c)
        return {'x': x, 'Sigma': Sigma, 'w': w, 'feat': self.feat}

    def velocity(self) -> Tensor:
        """(K, 3) d(mu)/dt -- constant per primitive, by construction."""
        Sigma4 = self.covariance4()
        b = Sigma4[:, :3, TIME_AXIS]
        c = Sigma4[:, TIME_AXIS, TIME_AXIS].clamp_min(1e-8)
        return b / c[:, None]

    def lifetime(self) -> Tensor:
        """(K,) temporal standard deviation, in units of the cycle."""
        return self.covariance4()[:, TIME_AXIS, TIME_AXIS].clamp_min(1e-8).sqrt()

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


# --------------------------------------------------------------------------- #
if __name__ == '__main__':
    torch.manual_seed(0)
    K = 2000
    m = Gaussian4D(Gaussian4DConfig(n_primitives=K))
    print(f'primitives : {K}')
    print(f'parameters : {m.n_parameters():,}  '
          f'({m.n_parameters() // K} per primitive, vs 12 for Gaussian3D)')

    # SO(4): orthogonal with unit determinant, for arbitrary rotor values.
    m.rotor.data.normal_()
    M = rotor_to_rotmat4(m.rotor)
    I = torch.eye(4).expand_as(M)
    print(f'rotor -> SO(4): |M M^T - I| {(M @ M.transpose(-1, -2) - I).abs().max():.2e}'
          f'   det {torch.linalg.det(M).mean():+.4f}')

    st = m.slice_at(0.0)
    ev = torch.linalg.eigvalsh(st['Sigma'])
    print(f"slice_at(0) : x {tuple(st['x'].shape)}  Sigma {tuple(st['Sigma'].shape)}  "
          f'conditional cov PSD {bool((ev > -1e-6).all())}')

    # The conditional mean must be exactly linear in t.
    x0, x1, x2 = (m.slice_at(v)['x'] for v in (0.0, 0.1, 0.2))
    print(f'mu(t) linear : {((x2 - x1) - (x1 - x0)).abs().max():.2e}')

    # And Sigma must not depend on t at all.
    s0, s1 = m.slice_at(0.0)['Sigma'], m.slice_at(0.7)['Sigma']
    print(f'Sigma(t) const: {(s1 - s0).abs().max():.2e}')

    w0 = m.slice_at(0.0)['w']
    print(f'lifetime (sd) : median {m.lifetime().median():.3f} cycles   '
          f'|velocity| median {m.velocity().norm(dim=-1).median():.3f}')
    print(f'weight at t=0 : {w0.min():.3e} .. {w0.max():.3e}')
