"""
A 3D primitive set whose parameters are periodic functions of cardiac phase.

Each primitive keeps its identity through the cycle and carries a *trajectory*
rather than a position: the static channels of `Gaussian3D` become the DC term
of a truncated Fourier series, and `H` harmonics are added per varying block.

    mu(t)    = mu    + sum_k [ a_k cos(2 pi k t) + b_k sin(2 pi k t) ]
    log_s(t) = log_s + ...          (wall thickening)
    feat(t)  = feat  + ...          (blood-pool signal through the cycle)

`t` is normalised phase in [0, 1), so periodicity and end-of-cycle closure hold
by construction -- there is no free end to drift.

Why this and not the two designs already in the tree
----------------------------------------------------
`Gaussian4D` (rotor) buys 18 channels by making a primitive a blob in (x,y,z,t)
that fades in and out: trajectories are straight lines and there is *no
inter-phase correspondence* to read off. An earlier Fourier deformation field
kept a canonical set and warped it by a shared function of
position, so motion was a field, not a per-primitive property.

Here motion is an explicit per-primitive property. Primitive `i` is the same
tissue element at every phase, its path is curved, and `velocity()` is closed
form -- which is what intramyocardial tracking needs. The cost is channels.

Sizing, measured on the 25-frame chain of one subject by projecting it and
re-rendering (the chain itself scores 38.34 dB):

    H    channels    vs 25 stacked    mean PSNR
    2          60             5.0x        34.72
    3          84             3.6x        35.69
    6         156             1.9x        36.93
    12        300             1.0x        38.33

H = 12 is Nyquist for 25 frames and recovers the source to 0.01 dB, which is
the check that the projection itself is exact. Everything below it is a real
trade, not free compression.

The sequence length a DiT sees is unchanged -- still K primitives, not 25 K.
Only the channel width grows. That is the point of the parameterisation, and
why the trade is worth taking: the generative prior does not reach the fitting
ceiling anyway, so fidelity preserved here that the prior cannot deliver is
capacity spent for nothing.

**Do not size this by how much a block varies.** The obvious heuristic --
compare each block's temporal variation against its jitter and drop the ones
that barely clear it -- gives the wrong answer. Signal-to-jitter runs mu 3.38,
feat 2.74, log_s 2.11, quat 1.78, logit_w 1.54, yet at H = 3 dropping the
bottom two costs 3.3 dB and `logit_w` (the *lowest* ratio) costs more than
`quat`. A normalised mixture is far more sensitive to small weight changes than
the parameter residual suggests. Hence all five blocks by default.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from .gaussians3d import Gaussian3D, Gaussian3DConfig, quat_to_rotmat

# block -> width; None means "as many channels as the appearance block".
BLOCKS = {'mu': 3, 'log_s': 3, 'quat': 4, 'logit_w': 1, 'feat': None}
#: Packing order. Fixed, so a packed array is interpretable without metadata
#: beyond the spec.
BLOCK_ORDER = ('mu', 'log_s', 'quat', 'logit_w', 'feat')


@dataclass(frozen=True)
class FourierSpec:
    """Layout of a packed temporal primitive array.

    A packed row is the twelve static channels -- the DC terms, in exactly the
    static layout, so `SLICES` still applies to the head of the row -- followed
    by cos and sin coefficients for each varying block in `BLOCK_ORDER`.

    `spec is None` anywhere in this codebase means a static array, and every
    static path stays byte-identical.
    """
    n_harmonics: int = 3
    varying: tuple[str, ...] = ('mu', 'log_s', 'feat')
    n_channels: int = 1

    def width(self, block: str) -> int:
        return self.n_channels if BLOCKS[block] is None else BLOCKS[block]

    @property
    def n_static(self) -> int:
        return 11 + self.n_channels

    @property
    def n_total(self) -> int:
        return self.n_static + sum(2 * self.n_harmonics * self.width(b)
                                   for b in self.varying)

    def offsets(self) -> dict[str, tuple[int, int]]:
        """block -> (start, stop) of its [cos | sin] coefficient span."""
        out, o = {}, self.n_static
        for b in BLOCK_ORDER:
            if b in self.varying:
                n = 2 * self.n_harmonics * self.width(b)
                out[b], o = (o, o + n), o + n
        return out


def evaluate_packed(params: np.ndarray, spec, t) -> np.ndarray:
    """Packed temporal rows -> the static (N, spec.n_static) rows at phase t.

    Mirrors `GaussianFourier._series` in numpy, for the loaders and packing
    scripts. Accepts scalar or array `t`; an array adds a leading axis.
    """
    tt = np.atleast_1d(np.asarray(t, np.float64))
    k = np.arange(1, spec.n_harmonics + 1)
    ang = 2.0 * np.pi * tt[:, None] * k[None, :]
    c, sn = np.cos(ang), np.sin(ang)                       # (G, H)

    head = params[..., :spec.n_static].astype(np.float64)
    out = np.broadcast_to(head, (len(tt),) + head.shape).copy()
    cuts = {'mu': (0, 3), 'log_s': (3, 6), 'quat': (6, 10),
            'logit_w': (10, 11), 'feat': (11, spec.n_static)}
    for b, (i, j) in spec.offsets().items():
        half, D, H = (j - i) // 2, spec.width(b), spec.n_harmonics
        cos_c = params[..., i:i + half].reshape(*params.shape[:-1], H, D)
        sin_c = params[..., i + half:j].reshape(*params.shape[:-1], H, D)
        a, b_ = cuts[b]
        out[..., a:b_] += (np.einsum('gh,...hd->g...d', c, cos_c)
                           + np.einsum('gh,...hd->g...d', sn, sin_c))
    return out if np.ndim(t) else out[0]

@dataclass
class GaussianFourierConfig(Gaussian3DConfig):
    n_harmonics: int = 3
    #: Which blocks get a trajectory. All five by default: holding any of them
    #: static costs render fidelity out of proportion to how much it varies
    #: (see the sizing note above), and the cheapest way back is always another
    #: block rather than another harmonic.
    varying: tuple[str, ...] = ('mu', 'log_s', 'quat', 'logit_w', 'feat')


class GaussianFourier(Gaussian3D):
    """K primitives whose parameters are truncated Fourier series in phase."""

    def __init__(self, cfg: GaussianFourierConfig):
        super().__init__(cfg)
        self.cfg = cfg
        H, K = cfg.n_harmonics, cfg.n_primitives
        bad = set(cfg.varying) - set(BLOCKS)
        if bad:
            raise ValueError(f'unknown block(s) {sorted(bad)}; '
                             f'expected a subset of {sorted(BLOCKS)}')
        self.widths = {b: (cfg.n_channels if BLOCKS[b] is None else BLOCKS[b])
                       for b in cfg.varying}
        # Zero-initialised: at construction the model *is* the static one, so a
        # fitted Gaussian3D can be adopted by copying its twelve channels.
        for b, D in self.widths.items():
            self.register_parameter(f'{b}_cos', nn.Parameter(torch.zeros(K, H, D)))
            self.register_parameter(f'{b}_sin', nn.Parameter(torch.zeros(K, H, D)))

    # ------------------------------------------------------------- basis --
    def _basis(self, t) -> tuple[Tensor, Tensor, bool]:
        """phase -> (cos, sin) of shape (T, H), plus whether t was scalar."""
        dev, dt = self.mu.device, self.mu.dtype
        tt = torch.as_tensor(t, device=dev, dtype=dt)
        scalar = tt.ndim == 0
        tt = tt.reshape(-1)
        k = torch.arange(1, self.cfg.n_harmonics + 1, device=dev, dtype=dt)
        ang = 2.0 * math.pi * tt[:, None] * k[None, :]
        return torch.cos(ang), torch.sin(ang), scalar

    def _series(self, block: str, t) -> Tensor:
        """(K, D) or (T, K, D): the block evaluated at phase t."""
        dc = getattr(self, block)
        dc = dc[:, None] if dc.ndim == 1 else dc            # logit_w -> (K, 1)
        if block not in self.widths:
            c, _, scalar = self._basis(t)
            return dc if scalar else dc[None].expand(c.shape[0], -1, -1)
        c, s, scalar = self._basis(t)
        out = (dc[None]
               + torch.einsum('th,khd->tkd', c, getattr(self, f'{block}_cos'))
               + torch.einsum('th,khd->tkd', s, getattr(self, f'{block}_sin')))
        return out[0] if scalar else out

    # ------------------------------------------------------- accessors --
    def mu_at(self, t) -> Tensor:
        return self._series('mu', t)

    def log_s_at(self, t) -> Tensor:
        return self._series('log_s', t)

    def quat_at(self, t) -> Tensor:
        q = self._series('quat', t)
        return q / (q.norm(dim=-1, keepdim=True) + 1e-8)

    def feat_at(self, t) -> Tensor:
        return self._series('feat', t)

    def w_at(self, t) -> Tensor:
        return torch.sigmoid(self._series('logit_w', t)).squeeze(-1)

    def covariance_at(self, t) -> Tensor:
        R = quat_to_rotmat(self.quat_at(t))
        S = torch.exp(self.log_s_at(t))
        return R @ torch.diag_embed(S ** 2) @ R.transpose(-1, -2)

    def state(self, t=0.0) -> dict[str, Tensor]:
        """The tensors `render.evaluate_knn` consumes, at phase `t`.

        Conditioning on a phase yields an ordinary static primitive set, so
        every renderer and metric already written applies unchanged.
        """
        return {'x': self.mu_at(t), 'Sigma': self.covariance_at(t),
                'w': self.w_at(t), 'feat': self.feat_at(t)}

    # --------------------------------------------------------- dynamics --
    def velocity(self, t) -> Tensor:
        """d mu / dt in canonical units per cycle -- analytic, not differenced.

        A finite difference of independently fitted frames is dominated by
        re-optimisation jitter (measured: 0.61 mm against a 0.74 mm step). The
        derivative of the series has no such floor.
        """
        if 'mu' not in self.widths:
            return torch.zeros_like(self.mu_at(t))
        c, s, scalar = self._basis(t)
        k = torch.arange(1, self.cfg.n_harmonics + 1,
                         device=self.mu.device, dtype=self.mu.dtype)
        w = 2.0 * math.pi * k
        out = (torch.einsum('th,khd->tkd', -s * w, self.mu_cos)
               + torch.einsum('th,khd->tkd', c * w, self.mu_sin))
        return out[0] if scalar else out

    def trajectory(self, n: int = 25) -> Tensor:
        """(n, K, 3): the closed path of every primitive over one cycle."""
        return self.mu_at(torch.arange(n, dtype=self.mu.dtype) / n)

    def amplitude(self) -> Tensor:
        """(K,) per-primitive motion amplitude, sqrt(sum_k |a_k|^2+|b_k|^2)."""
        if 'mu' not in self.widths:
            return torch.zeros(self.mu.shape[0], device=self.mu.device)
        return (self.mu_cos ** 2 + self.mu_sin ** 2).sum((1, 2)).sqrt()

    # ------------------------------------------------------------ adopt --
    @torch.no_grad()
    def load_static(self, model: Gaussian3D):
        """Adopt a fitted static set as the DC term; coefficients stay zero."""
        for n in ('mu', 'log_s', 'quat', 'logit_w', 'feat'):
            getattr(self, n).copy_(getattr(model, n))
        return self

    @classmethod
    @torch.no_grad()
    def from_frames(cls, params: Tensor, cfg: GaussianFourierConfig | None = None):
        """Least-squares fit to a (T, K, 12) stack of per-frame parameters.

        Truncating the rFFT *is* the least-squares fit on a uniform phase grid,
        so this is exact, not iterative. Quaternion signs are aligned to frame 0
        first -- q and -q are the same rotation, and an unaligned flip would
        inject a spurious harmonic.
        """
        P = torch.as_tensor(params, dtype=torch.float32).clone()
        T, K, C = P.shape
        cfg = cfg or GaussianFourierConfig(n_primitives=K, n_channels=C - 11)
        cfg.n_primitives, cfg.n_channels = K, C - 11
        if cfg.n_harmonics > T // 2:
            raise ValueError(f'{cfg.n_harmonics} harmonics exceeds Nyquist '
                             f'({T // 2}) for {T} frames')
        q = P[:, :, 6:10]
        P[:, :, 6:10] = torch.where((q * q[0]).sum(-1, keepdim=True) < 0, -q, q)

        m = cls(cfg)
        cuts = {'mu': (0, 3), 'log_s': (3, 6), 'quat': (6, 10),
                'logit_w': (10, 11), 'feat': (11, C)}
        for b, (i, j) in cuts.items():
            x = P[:, :, i:j]
            dc = x.mean(0)
            getattr(m, b).copy_(dc.squeeze(-1) if b == 'logit_w' else dc)
            if b not in m.widths:
                continue
            F = torch.fft.rfft(x - dc[None], dim=0)[1:cfg.n_harmonics + 1]
            getattr(m, f'{b}_cos').copy_((2.0 / T) * F.real.permute(1, 0, 2))
            getattr(m, f'{b}_sin').copy_((-2.0 / T) * F.imag.permute(1, 0, 2))
        return m

    # --------------------------------------------------------- packing --
    def spec(self) -> FourierSpec:
        return FourierSpec(self.cfg.n_harmonics, tuple(self.cfg.varying),
                           self.cfg.n_channels)

    def per_primitive_names(self) -> tuple[str, ...]:
        """Static five plus every coefficient tensor.

        Without this the densifier would relocate a primitive's position and
        leave its trajectory behind, so a revived primitive would inherit a
        dead one's motion.
        """
        return super().per_primitive_names() + tuple(
            f'{b}_{p}' for b in BLOCK_ORDER if b in self.widths
            for p in ('cos', 'sin'))

    @torch.no_grad()
    def pack(self) -> Tensor:
        """(K, spec.n_total). Head is the static layout, verbatim."""
        K = self.mu.shape[0]
        cols = [self.mu, self.log_s, self.quat, self.logit_w[:, None], self.feat]
        for b in BLOCK_ORDER:
            if b in self.widths:
                cols += [getattr(self, f'{b}_cos').reshape(K, -1),
                         getattr(self, f'{b}_sin').reshape(K, -1)]
        return torch.cat(cols, dim=1)

    @classmethod
    @torch.no_grad()
    def from_packed(cls, packed, spec: FourierSpec):
        P = torch.as_tensor(packed, dtype=torch.float32)
        cfg = GaussianFourierConfig(n_primitives=P.shape[0],
                                    n_channels=spec.n_channels,
                                    n_harmonics=spec.n_harmonics,
                                    varying=spec.varying)
        m = cls(cfg)
        m.mu.copy_(P[:, 0:3]); m.log_s.copy_(P[:, 3:6]); m.quat.copy_(P[:, 6:10])
        m.logit_w.copy_(P[:, 10]); m.feat.copy_(P[:, 11:spec.n_static])
        H = spec.n_harmonics
        for b, (i, j) in spec.offsets().items():
            half = (j - i) // 2
            D = spec.width(b)
            getattr(m, f'{b}_cos').copy_(P[:, i:i + half].reshape(-1, H, D))
            getattr(m, f'{b}_sin').copy_(P[:, i + half:j].reshape(-1, H, D))
        return m

    # ------------------------------------------------------------ sizes --
    def channels_per_primitive(self) -> int:
        return 11 + self.cfg.n_channels + sum(
            2 * self.cfg.n_harmonics * D for D in self.widths.values())


# --------------------------------------------------------------------------- #
if __name__ == '__main__':
    import numpy as np
    from pathlib import Path

    import sys
    D = Path(sys.argv[1])                        # a subject's warm-started chain: <dir>/t1.npy ... t25.npy
    ELL = 60.0
    P = torch.tensor(np.stack([np.load(D / f't{i}.npy') for i in range(1, 26)]))
    print(f'source: {tuple(P.shape)} (T, K, C) warm-started chain\n')

    grid = torch.arange(25, dtype=torch.float32) / 25
    print(f"{'H':>3}{'varying':<26}{'chan/prim':>11}{'res mu':>10}"
          f"{'res log_s':>11}{'res feat':>10}")
    for H, varying in [(3, ('mu',)), (3, ('mu', 'feat')),
                       (3, ('mu', 'log_s', 'feat')),
                       (3, ('mu', 'log_s', 'quat', 'logit_w', 'feat')),
                       (1, ('mu', 'log_s', 'feat')),
                       (6, ('mu', 'log_s', 'feat'))]:
        cfg = GaussianFourierConfig(n_primitives=P.shape[1], n_channels=1,
                                    n_harmonics=H, varying=varying)
        m = GaussianFourier.from_frames(P, cfg)
        r = [(m.mu_at(grid) - P[:, :, 0:3]).norm(dim=-1).median().item() * ELL,
             (m.log_s_at(grid) - P[:, :, 3:6]).abs().median().item(),
             (m.feat_at(grid) - P[:, :, 11:]).abs().median().item()]
        print(f'{H:3d}{",".join(varying):<26}{m.channels_per_primitive():11d}'
              f'{r[0]:7.3f}mm{r[1]:11.4f}{r[2]:10.4f}')

    cfg = GaussianFourierConfig(n_primitives=P.shape[1], n_channels=1)
    m = GaussianFourier.from_frames(P, cfg)
    print(f'\nstacked 25 frames would be {25 * 12} channels/primitive; '
          f'this is {m.channels_per_primitive()}')
    a = m.amplitude() * ELL
    print(f'amplitude  : median {a.median():.2f} mm, '
          f'99th pct {a.quantile(0.99):.2f} mm')
    v = m.velocity(0.25).norm(dim=-1) * ELL
    print(f'|velocity| : median {v.median():.1f} mm/cycle at t=0.25')
    st = m.state(0.25)
    print(f"state(t)   : x {tuple(st['x'].shape)}  Sigma "
          f"{tuple(st['Sigma'].shape)}  w {tuple(st['w'].shape)}")
    tr = m.trajectory(25)
    print(f'closure    : |mu(0) - mu(1)| = '
          f'{(tr[0] - m.mu_at(1.0)).norm(dim=-1).max():.2e} (exact by design)')
