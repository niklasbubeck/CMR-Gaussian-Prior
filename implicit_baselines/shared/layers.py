"""
Building blocks of the coordinate MLPs of every pipeline (metalearn/, single_subject/), so that the
architecture options, encodings, activations and initialisations are the same code everywhere.

Architecture (ArchConfig, add_arch_args): (x, y, z, t) -> time features (x, y, z, sin 2 pi t, cos 2 pi t) -> encoding ->
--depth hidden layers of --width units with --activation -> linear output (--output-act). Defaults: SIREN (sine), no
encoding, depth 5, the width from the parameter budget (shared/sizing.py).

Encodings of the 5 time-featured inputs p (the raw inputs are not concatenated):
  none      p itself (5 dims)
  nerf      sin / cos(2^k pi p_d) per input d, k = 0 .. --n-freqs - 1 for x, y, z and k = 0 .. --n-freqs-time - 1 for
            the two time features: 2 (3 n_freqs + 2 n_freqs_time) dims (58 with 7 / 4)
  fourier   sin / cos(2 pi p B) with fixed B (5, --n-features), entries N(0, --sigma^2) for x, y, z and
            N(0, --sigma-time^2) for the time features (Gaussian random Fourier features, Tancik et al. 2020; drawn from
            --model-seed): 2 n_features dims
Always computed in float32, without a matmul (TF32 / bf16 would round the phases of high frequencies).

Activations: relu, leaky_relu (0.01), gelu, silu, softplus (beta 100), tanh, sine = sin(omega h) (SIREN, Sitzmann et al.
2020), gauss = exp(-(omega h)^2) (Ramasinghe & Lucey 2022). --omega 0 means the default: 10 for sine and gauss (SIREN used 30 for images).

Initialisation (init_linear; weights (fan_in, fan_out)); biases U(+-1/sqrt(fan_in)) everywhere (nn.Linear's default):
  sine      first layer U(+-1/fan_in), every later layer and the output U(+-sqrt(6 / fan_in) / omega)
  relu, leaky_relu, gelu, silu   He normal N(0, 2 / fan_in); the output layer U(+-1/sqrt(fan_in))
  tanh      Xavier normal N(0, 2 / (fan_in + fan_out)); the output layer U(+-1/sqrt(fan_in))
  gauss, softplus   U(+-1/sqrt(fan_in))
"""
import math
from dataclasses import dataclass, fields

import torch
import torch.nn as nn
import torch.nn.functional as F

from .coords import N_SPACE, TIME_MODES, time_feature_count

ACTIVATIONS = ("relu", "leaky_relu", "gelu", "silu", "softplus", "tanh", "sine", "gauss")
ENCODINGS = ("none", "nerf", "fourier")
DEFAULT_OMEGA = {"sine": 10.0, "gauss": 10.0}           # SIREN used 30 for images; 10 suits these smooth cines


@dataclass
class ArchConfig:
    depth: int = 5                            # hidden layers
    width: int | None = None                  # hidden units (None: from the parameter budget, shared/sizing.py)
    activation: str = "sine"
    omega: float = 0.0                        # sine: sin(omega h), gauss: exp(-(omega h)^2); 0 = DEFAULT_OMEGA
    encoding: str = "none"                    # none | nerf | fourier
    n_freqs: int = 7                          # nerf: sin / cos(2^k pi p), k < n_freqs (space)
    n_freqs_time: int = 4                     # ... and k < n_freqs_time (time features)
    n_features: int = 256                     # fourier: sin / cos(2 pi p B), B (5, n_features)
    sigma: float = 4.0                        # fourier: std of B's spatial rows
    sigma_time: float = 1.0                   # fourier: std of B's time rows
    time_mode: str = "periodic"               # periodic | linear (shared/coords.py)
    output_act: str = "none"                  # none | sigmoid
    seed: int = 0                             # initialisation and fourier frequencies

    @property
    def in_features(self) -> int:
        """Inputs of the encoding: x, y, z and the time features."""
        return N_SPACE + time_feature_count(self.time_mode)

    @classmethod
    def from_dict(cls, d: dict):
        names = {f.name for f in fields(cls)}
        return cls(**{k: (tuple(v) if k == "skips" else v) for k, v in d.items() if k in names})

    def validate(self) -> None:
        if self.activation not in ACTIVATIONS or self.encoding not in ENCODINGS or self.time_mode not in TIME_MODES:
            raise ValueError(f"unknown activation / encoding / time mode in {self}")
        if self.depth < 1:
            raise ValueError("depth must be >= 1")


def add_arch_args(g, omega: float | None = None) -> None:
    """The architecture options shared by every pipeline (defaults of ArchConfig; omega: another default --omega, e.g.
    shared/recipe.py's for single_subject and metalearn)."""
    c = ArchConfig()
    g.add_argument("--depth", type=int, default=c.depth, help="Hidden layers. Default: %(default)s")
    g.add_argument("--width", type=int, default=None,
                   help="Hidden units per layer. Default: solved for --param-fraction of a typical subject's voxels "
                        "(shared/sizing.py)")
    g.add_argument("--activation", choices=ACTIVATIONS, default=c.activation,
                   help="Hidden activation: sine = SIREN sin(omega h), gauss = exp(-(omega h)^2) (--precision auto runs "
                        "both in fp32). Default: %(default)s")
    g.add_argument("--omega", type=float, default=c.omega if omega is None else omega,
                   help="sine frequency / gauss sharpness; 0: 10 (sine and gauss). Default: %(default)s")
    g.add_argument("--encoding", choices=ENCODINGS, default=c.encoding,
                   help="Positional encoding of (x, y, z, sin 2 pi t, cos 2 pi t), replacing them: nerf = "
                        "sin / cos(2^k pi p), fourier = Gaussian random Fourier features. Default: %(default)s")
    g.add_argument("--n-freqs", type=int, default=c.n_freqs,
                   help="nerf: frequencies 2^k pi, k < n, per spatial input. Default: %(default)s")
    g.add_argument("--n-freqs-time", type=int, default=c.n_freqs_time,
                   help="nerf: frequencies per time feature (periodic: 4 reaches the ~25 harmonics of 50 frames; "
                        "linear t: 7). Default: %(default)s")
    g.add_argument("--n-features", type=int, default=c.n_features,
                   help="fourier: random frequencies (encoding size 2x). Default: %(default)s")
    g.add_argument("--sigma", type=float, default=c.sigma,
                   help="fourier: std of the spatial frequencies in cycles per unit (1 unit = 100 mm; sigma 4: typical "
                        "wavelength 25 mm). Higher sigma: finer detail. Default: %(default)s")
    g.add_argument("--sigma-time", type=float, default=c.sigma_time,
                   help="fourier: std of the time-feature frequencies. Default: %(default)s")
    g.add_argument("--time-mode", choices=TIME_MODES, default=c.time_mode,
                   help="periodic = (sin, cos)(2 pi t), the cardiac phase on a circle; linear = t itself. "
                        "Default: %(default)s")
    g.add_argument("--output-act", choices=("none", "sigmoid"), default=c.output_act,
                   help="Output activation (intensities are in [0, 1]). Default: %(default)s")
    g.add_argument("--model-seed", type=int, default=c.seed,
                   help="Initialisation (and fourier frequency) seed. Default: %(default)s")


def arch_kwargs(args) -> dict:
    """ArchConfig fields from the arguments of add_arch_args."""
    return dict(depth=args.depth, width=args.width, activation=args.activation, omega=args.omega,
                encoding=args.encoding, n_freqs=args.n_freqs, n_freqs_time=args.n_freqs_time,
                n_features=args.n_features, sigma=args.sigma, sigma_time=args.sigma_time, time_mode=args.time_mode,
                output_act=args.output_act, seed=args.model_seed)


def omega_of(cfg) -> float:
    return cfg.omega or DEFAULT_OMEGA.get(cfg.activation, 1.0)


def activate(h: torch.Tensor, activation: str, omega: float) -> torch.Tensor:
    if activation == "sine":
        return torch.sin(omega * h)
    if activation == "gauss":
        return torch.exp(-(omega * h) ** 2)
    if activation == "leaky_relu":
        return F.leaky_relu(h, 0.01)
    if activation == "softplus":
        return F.softplus(h, beta=100)
    return {"relu": F.relu, "gelu": F.gelu, "silu": F.silu, "tanh": torch.tanh}[activation](h)


class Encoding(nn.Module):
    """The positional encoding of the time-featured inputs p (..., in_features) -> (..., out_dim), float32 (module
    docstring). B (in_features, n) is fixed: per-input powers of two times pi (nerf), Gaussian (fourier), or none."""

    def __init__(self, cfg: ArchConfig):
        super().__init__()
        C = cfg.in_features
        if cfg.encoding == "nerf":
            cols = []
            for d in range(C):
                for k in range(cfg.n_freqs if d < N_SPACE else cfg.n_freqs_time):
                    cols.append(torch.zeros(C))
                    cols[-1][d] = 2.0 ** k * math.pi
            B = torch.stack(cols, 1) if cols else torch.zeros(C, 0)
        elif cfg.encoding == "fourier":
            g = torch.Generator().manual_seed(cfg.seed)
            B = torch.randn(C, cfg.n_features, generator=g) * 2 * math.pi
            B[:N_SPACE] *= cfg.sigma
            B[N_SPACE:] *= cfg.sigma_time
        else:
            B = None
        self.register_buffer("B", B)
        self.out_dim = C if B is None else 2 * B.shape[1]
        if self.out_dim == 0:
            raise ValueError("the encoding has no frequencies")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(x.device.type, enabled=False):
            x = x.float()
            if self.B is None:
                return x
            p = x[..., :1] * self.B[0]
            for d in range(1, x.shape[-1]):
                p = p + x[..., d:d + 1] * self.B[d]
            return torch.cat([torch.sin(p), torch.cos(p)], -1)


def init_linear(activation: str, omega: float, fan_in: int, fan_out: int, first: bool, last: bool,
                g: torch.Generator, bias_fan_in: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """(weight (fan_in, fan_out), bias (fan_out,)) of a linear layer (module docstring). bias_fan_in: the fan-in of the
    whole layer when only a block of its columns is initialised here (default fan_in)."""
    def uniform(bound, *shape):
        return (torch.rand(*shape, generator=g) * 2 - 1) * bound

    b = uniform(1 / math.sqrt(bias_fan_in or fan_in), fan_out)
    if activation == "sine":                                        # SIREN (Sitzmann et al. 2020), also the output
        w = uniform(1 / fan_in if first else math.sqrt(6 / fan_in) / omega, fan_in, fan_out)
    elif last or activation in ("gauss", "softplus"):               # nn.Linear default
        w = uniform(1 / math.sqrt(fan_in), fan_in, fan_out)
    elif activation == "tanh":                                      # Xavier normal
        w = torch.randn(fan_in, fan_out, generator=g) * math.sqrt(2 / (fan_in + fan_out))
    else:                                                           # He (Kaiming) normal, fan_in
        w = torch.randn(fan_in, fan_out, generator=g) * math.sqrt(2 / fan_in)
    return w, b


def mlp_init(cfg: ArchConfig, in_dim: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """[(weight (fan_in, fan_out), bias)] of the plain MLP in_dim -> width (depth times) -> 1, from a generator seeded
    with cfg.seed + 1: the same initial network in metalearn/ and single_subject/."""
    g = torch.Generator().manual_seed(cfg.seed + 1)
    dims = [in_dim] + [cfg.width] * cfg.depth + [1]
    n = len(dims) - 1
    return [init_linear(cfg.activation, omega_of(cfg), fi, fo, l == 0, l == n - 1, g)
            for l, (fi, fo) in enumerate(zip(dims[:-1], dims[1:]))]
