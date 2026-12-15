"""
The feature-grid model (Neural Volumes-style, Lombardi et al. 2019) of feat_grid_cohort/ (one grid per subject, ONE decoder
shared by the cohort, not part of the per-subject budget); a single-subject variant has grid and decoder per subject, both
counted: every subject is --grid-levels L dense 3D grids of --grid-features C features per vertex over a fixed box of
the canonical world, each level with half the cell size of the previous one, read by trilinear interpolation
(F.grid_sample, one call per level; the levels' features concatenated) and decoded by an MLP. Plain PyTorch only.

  geometry  the box (normalised coordinates, shared/coords.py: x, y / sampling radius, z / 100 mm, origin at the LV
            centre): x, y in [-1, 1] (the sampling cylinder), z the training cohort's SAX region pixels (2nd percentile
            of the subjects' lowest, 98th of their highest) widened by 2 sigma of the through-plane PSF; the same box for
            every subject, so a vertex means roughly the same anatomy in all of them. Points outside the box (long-axis
            planes, PSF tails) read the nearest boundary features (padding_mode border)
  coords    --grid-coords disc (cohort default): the in-plane sampling disc mapped onto a square by the equal-area
            concentric map (Shirley & Chiu 1997, inverse: disc -> square) and an ordinary grid there -- only the disc,
            every cell the same area, continuous everywhere (creases along the square's diagonals), z linear;
            cartesian (single-subject default): x, y, z vertices over the box
  grid      per level C x Rz x Ry x Rx vertices (align_corners: the first / last vertex on the box faces), the
            parameters of all levels together closest to the per-subject budget (--params / --param-fraction; may be
            slightly above it). One level: the resolution with nearly cubic cells (--grid-max-aspect: largest /
            smallest cell side) closest to the budget; L levels: cells of s, 2s, 4s, ... mm (finest first; each axis
            ceil(extent / cell) + 1 vertices; disc: the z side within +-20 % of the in-plane one), s the finest cell
            size that brings the total closest to it
  decoder   L x C [+ the position, --mlp-coord-freqs] -> --mlp-width (--mlp-depth layers of --mlp-activation: sine =
            sin(--mlp-omega h), SIREN-initialised, or relu, He-initialised) -> 1
Defaults (GridConfig, the cohort's): the 2026-11-19 sweep's best -- disc, 3 levels x 2 features, sine 64 x 2 on the
features only.
"""
import math
import statistics
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cardiac_eval.sax import frame_slice
from implicit_baselines.shared import layers, sizing
from implicit_baselines.shared.coords import Z_SCALE_MM

FWHM_TO_SIGMA = 1 / (2 * math.sqrt(2 * math.log(2)))
AUTO_WIDTHS = (64, 32, 16, 8)                             # single subject, --mlp-width auto: the widest within
AUTO_SHARE = 0.25                                          # this share of the per-subject budget
Z_SCALES = (1.0, 0.95, 1.05, 0.9, 1.1, 0.85, 1.15, 0.8, 1.2)   # disc: z cell side within +-20 % of in-plane


@dataclass
class GridConfig:
    features: int = 2                         # C: features per vertex (per level)
    levels: tuple = ((2, 2, 2),)              # every level's (x, y, z) vertices, coarse to fine (set by plan)
    coords: str = "disc"                      # disc (equal-area concentric map) | cartesian
    box_lo: tuple = (-1.0, -1.0, -0.5)        # the box in normalised coordinates
    box_hi: tuple = (1.0, 1.0, 0.5)
    mlp_width: int = 64
    mlp_depth: int = 2
    mlp_activation: str = "sine"              # sine (SIREN: sin(mlp_omega h)) | relu
    mlp_omega: float = 30.0
    coord_freqs: int = -1                     # MLP position input: -1 none, 0 (x, y, z), K: + K sin / cos bands
    init_std: float = 0.01                    # initial grids N(0, init_std^2)
    seed: int = 0

    @classmethod
    def from_dict(cls, d: dict) -> "GridConfig":
        d = dict(d, levels=tuple(tuple(r) for r in d["levels"]), box_lo=tuple(d["box_lo"]), box_hi=tuple(d["box_hi"]))
        return cls(**d)

    @property
    def grid_params(self) -> int:
        return self.features * sum(math.prod(r) for r in self.levels)

    @property
    def coord_features(self) -> int:
        return 0 if self.coord_freqs < 0 else 3 + 6 * self.coord_freqs

    @property
    def feature_dim(self) -> int:
        return len(self.levels) * self.features

    @property
    def in_features(self) -> int:
        """The MLP's input: the features (+ the position)."""
        return self.feature_dim + self.coord_features


def disc_to_square(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The inverse concentric map (Shirley & Chiu 1997): the unit disc onto the square [-1, 1]^2, area-preserving
    (dA_square = 4 / pi dA_disc) and continuous; points outside the disc land outside the square (border padding)."""
    r = torch.sqrt(x * x + y * y)
    phi = torch.atan2(y, x)
    phi = torch.where(phi < -math.pi / 4, phi + 2 * math.pi, phi)               # [-pi/4, 7pi/4)
    q = math.pi / 4
    w0 = phi < q                                                                 # right wedge: a = r
    w1 = (phi >= q) & (phi < 3 * q)                                              # top: b = r
    w2 = (phi >= 3 * q) & (phi < 5 * q)                                          # left: a = -r
    a = torch.where(w0, r, torch.where(w1, -(phi - 2 * q) / q * r, torch.where(w2, -r, (phi - 6 * q) / q * r)))
    b = torch.where(w0, phi / q * r, torch.where(w1, r, torch.where(w2, -(phi - 4 * q) / q * r, -r)))
    return a, b


def mlp_params(cfg: GridConfig) -> int:
    i, w, d = cfg.in_features, cfg.mlp_width, cfg.mlp_depth
    return i * w + w + (d - 1) * (w * w + w) + w + 1


def solve_resolution(budget: float, features: int, ext_mm: tuple[float, float, float],
                     max_aspect: float = 1.25, max_over: float = 0.1) -> tuple[int, int, int]:
    """The resolution (vertices per axis) whose features x Rx x Ry x Rz is closest to the budget -- below or above
    (at most max_over above) -- among those with nearly cubic cells: the largest cell side over the smallest at most
    max_aspect (relaxed by 1.25x steps if nothing qualifies); ties go to the more cubic one."""
    top = budget * (1 + max_over) / features              # most vertices allowed
    tol = max_aspect
    while True:
        best = None
        rx = 2
        while rx * 4 <= top:
            ry = 2
            while rx * ry * 2 <= top:
                rz = 2
                while rx * ry * rz <= top:
                    cells = (ext_mm[0] / (rx - 1), ext_mm[1] / (ry - 1), ext_mm[2] / (rz - 1))
                    aspect = max(cells) / min(cells)
                    if aspect <= tol:
                        key = (abs(features * rx * ry * rz - budget), aspect)
                        if best is None or key < best[0]:
                            best = (key, (rx, ry, rz))
                    rz += 1
                ry += 1
            rx += 1
        if best is not None:
            return best[1]
        if top < 8:
            raise SystemExit(f"grid: {budget:.0f} parameters cannot hold {features} features x 2^3 vertices; lower "
                             f"--grid-features or raise --params / --param-fraction")
        tol *= 1.25


def solve_levels(budget: float, features: int, levels: int, ext_mm: tuple[float, float, float],
                 max_over: float = 0.1, z_scales: tuple = (1.0,)) -> tuple[tuple[int, int, int], ...]:
    """L dense levels with cells of s x 2^(L-1-l) mm (level l, coarse to fine; each axis ceil(extent / cell)
    + 1 vertices, at least 2), cubic or (z_scales) with the z side scaled by one of z_scales: the finest cell s (and
    z scale) whose total features x vertices is closest to the budget (at most max_over above it); ties to the more
    cubic cells."""
    def layout(s, zs):
        return tuple(tuple(max(2, math.ceil(e / (s * k * 2 ** (levels - 1 - l))) + 1)
                           for e, k in zip(ext_mm, (1.0, 1.0, zs))) for l in range(levels))

    best, s = None, max(ext_mm) / 2 ** 12
    while s <= 2 * max(ext_mm):
        for zs in z_scales:
            lay = layout(s, zs)
            p = features * sum(math.prod(r) for r in lay)
            key = (abs(p - budget), abs(zs - 1))
            if p <= budget * (1 + max_over) and (best is None or key < best[0]):
                best = (key, lay)
        s *= 1.002
    if best is None:
        raise SystemExit(f"grid: {budget:.0f} parameters cannot hold {levels} levels x {features} features; lower "
                         f"--grid-levels / --grid-features or raise --params / --param-fraction")
    return best[1]


def describe(cfg: GridConfig, radius_mm: float | None = None) -> str:
    lv = []
    for r in cfg.levels:
        cell = ""
        z = (cfg.box_hi[2] - cfg.box_lo[2]) * Z_SCALE_MM / (r[2] - 1)
        if radius_mm and cfg.coords == "disc":
            cell = f" (~{math.sqrt(math.pi) * radius_mm / (r[0] - 1):.1f} mm equal-area cells, z {z:.1f} mm)"
        elif radius_mm:
            cell = f" ({(cfg.box_hi[0] - cfg.box_lo[0]) * radius_mm / (r[0] - 1):.1f} x {z:.1f} mm)"
        lv.append("x".join(map(str, r)) + cell)
    kind = "disc (equal-area concentric map) " if cfg.coords == "disc" else "cartesian "
    head = (f"{kind}grid {cfg.features} features x " + lv[0] + " vertices" if len(lv) == 1 else
            f"{kind}grid {len(lv)} levels x {cfg.features} features ({', '.join(lv)} vertices)")
    act = "ReLU" if cfg.mlp_activation == "relu" else f"{cfg.mlp_activation}, omega {cfg.mlp_omega:g}"
    pos = f" + {cfg.coord_features} position inputs" if cfg.coord_freqs >= 0 else ""
    return (f"{head} = {cfg.grid_params} params per subject; decoder MLP {cfg.in_features}{pos} -> "
            f"{cfg.mlp_width} x {cfg.mlp_depth} ({act}) -> 1: {mlp_params(cfg) / 1e3:.1f} k params")


class MLP(nn.Module):
    """in -> width (activation, depth times) -> 1, initialised by shared/layers.py init_linear from seed + 1: relu
    He, sine SIREN (first layer U(+-1/fan_in), later ones and the output U(+-sqrt(6 / fan_in) / omega))."""

    def __init__(self, in_features: int, width: int, depth: int, seed: int = 0, activation: str = "sine",
                 omega: float = 30.0):
        super().__init__()
        self.activation, self.omega = activation, float(omega)
        g = torch.Generator().manual_seed(seed + 1)
        dims = [in_features] + [width] * depth + [1]
        self.linears = nn.ModuleList()
        for i in range(len(dims) - 1):
            w, b = layers.init_linear(activation, self.omega, dims[i], dims[i + 1], first=i == 0,
                                      last=i == len(dims) - 2, g=g)
            lin = nn.Linear(dims[i], dims[i + 1])
            with torch.no_grad():
                lin.weight.copy_(w.T)
                lin.bias.copy_(b)
            self.linears.append(lin)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        for lin in self.linears[:-1]:
            h = layers.activate(lin(h), self.activation, self.omega)
        return self.linears[-1](h).squeeze(-1)


class GridDecoder(nn.Module):
    """forward(grids (B, P) flattened per-subject grids, x (B, N, 4) normalised coordinates) -> (B, N): each point read
    from its own subject's grid (trilinear, border padding) and decoded by the MLP."""

    def __init__(self, cfg: GridConfig):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("lo", torch.tensor(cfg.box_lo, dtype=torch.float32), persistent=False)
        self.register_buffer("hi", torch.tensor(cfg.box_hi, dtype=torch.float32), persistent=False)
        self.mlp = MLP(cfg.in_features, cfg.mlp_width, cfg.mlp_depth, cfg.seed, cfg.mlp_activation, cfg.mlp_omega)

    def features(self, grids: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        B, N = x.shape[:2]
        C = self.cfg.features
        u = 2 * (x[..., :3].float() - self.lo) / (self.hi - self.lo) - 1         # the box -> [-1, 1] (x, y, z)
        if self.cfg.coords == "disc":             # the disc -> the square, area-preserving; then a plain grid
            sa, sb = disc_to_square(x[..., 0].float(), x[..., 1].float())
            g = torch.stack([sa, sb, u[..., 2]], -1).view(B, 1, 1, N, 3)
        else:
            g = u.view(B, 1, 1, N, 3)
        flat, feats, o = grids.float(), [], 0
        for rx, ry, rz in self.cfg.levels:                                         # coarse to fine, concatenated
            n = C * rx * ry * rz
            vol = flat[:, o:o + n].reshape(B, C, rz, ry, rx)                         # (B, C, D=z, H=y, W=x)
            o += n
            f = F.grid_sample(vol, g, mode="bilinear", padding_mode="border", align_corners=True)
            feats.append(f.reshape(B, C, N).transpose(1, 2))                         # (B, N, C)
        f = torch.cat(feats, -1) if len(feats) > 1 else feats[0]
        if self.cfg.coord_freqs < 0:
            return f
        v = u.clamp(-1, 1)
        pe = [v] + [fn((2 ** k) * math.pi * v) for k in range(self.cfg.coord_freqs) for fn in (torch.sin, torch.cos)]
        return torch.cat([f, *pe], -1)

    def forward(self, grids: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.features(grids, x))


def make_grids(n: int, cfg: GridConfig) -> nn.Embedding:
    """n subjects' flattened grids as one table with sparse gradients (only a batch's subjects are touched), N(0, init_std^2) from seed + 2."""
    emb = nn.Embedding(n, cfg.grid_params, sparse=True)
    g = torch.Generator().manual_seed(cfg.seed + 2)
    with torch.no_grad():
        emb.weight.copy_(torch.randn(n, cfg.grid_params, generator=g) * cfg.init_std)
    return emb


# ------------------------------------------------------------------------------ arguments and sizing (both pipelines)

def add_model_args(ap, single: bool = False) -> None:
    """The grid and decoder options of feat_grid_cohort/train.py and (single: the decoder is the subject's own,
    counted in its budget; auto width; cartesian, ReLU) a single-subject fit. Cohort defaults: GridConfig's."""
    c = GridConfig()
    g = ap.add_argument_group("feature grid and decoder (feat_grid_cohort/models.py)")
    g.add_argument("--grid-features", type=int, default=c.features,
                   help="Features per vertex C (per level). Default: %(default)s")
    g.add_argument("--grid-levels", type=int, default=3,
                   help="Dense resolution levels L, each with half the cell size of the previous one; the per-subject "
                        "budget covers all of them. Default: %(default)s")
    g.add_argument("--grid-coords", choices=("disc", "cartesian"), default="cartesian" if single else c.coords,
                   help="disc: the sampling disc mapped onto a square by the equal-area concentric map, a plain grid "
                        "there (equal-area cells); cartesian: x, y, z vertices over the box. Default: %(default)s")
    g.add_argument("--grid-max-aspect", type=float, default=1.25,
                   help="One level: largest over smallest cell side of the grid, the resolution closest to the budget "
                        "among those within it. Default: %(default)s")
    g.add_argument("--grid-init-std", type=float, default=c.init_std,
                   help="Initial grid features N(0, std^2). Default: %(default)s")
    g.add_argument("--mlp-width", type=int, default=None if single else c.mlp_width,
                   help="Decoder hidden units. Default: " + (
                       f"auto -- the widest of {'/'.join(map(str, AUTO_WIDTHS))} whose decoder takes at most "
                       f"{AUTO_SHARE:.0%} of the budget" if single else "%(default)s").replace("%", "%%").replace("%%(", "%("))
    g.add_argument("--mlp-depth", type=int, default=c.mlp_depth,
                   help="Decoder hidden layers. Default: %(default)s")
    g.add_argument("--mlp-activation", choices=("sine", "relu"), default="relu" if single else c.mlp_activation,
                   help="Decoder activation: sine (SIREN: sin(--mlp-omega h), SIREN init; runs in fp32 with --precision "
                        "auto) or relu (He init). Default: %(default)s")
    g.add_argument("--mlp-omega", type=float, default=c.mlp_omega,
                   help="sine: the frequency omega. Default: %(default)s")
    g.add_argument("--mlp-coord-freqs", type=int, default=c.coord_freqs,
                   help="Also feed the decoder the position: -1 no, 0 x, y, z, K + sin / cos(2^k pi u), k < K. "
                        "Default: %(default)s")
    g.add_argument("--model-seed", type=int, default=c.seed, help="Initialisation seed. Default: %(default)s")


def cohort_geometry(data_dir: Path, ids: list[str], frames: str, workers: int = 8) -> dict:
    """The sizing statistics of shared/sizing.py (region pixels per slice, median slices and loaded frames) and the z
    range of the cohort's SAX region pixels (world mm: 2nd percentile of the subjects' lowest, 98th of their highest),
    reading only SAX headers and region masks."""
    def one(sid):
        d = Path(data_dir) / sid
        T = int(nib.load(str(d / "SAX.nii.gz")).shape[3])
        reg = nib.load(str(d / "SAX_region.nii.gz"))
        m = np.asanyarray(reg.dataobj)
        m = m.reshape(m.shape[:3]) > 0
        z = np.argwhere(m) @ np.asarray(reg.affine)[2, :3] + reg.affine[2, 3]
        return int(m.sum()), m.shape[2], len(range(*frame_slice(frames, T).indices(T))), float(z.min()), float(z.max())
    with ThreadPoolExecutor(max(1, workers)) as ex:
        r = list(ex.map(one, ids))
    return dict(px_per_slice=sum(a[0] for a in r) / sum(a[1] for a in r),
                median_slices=float(statistics.median(a[1] for a in r)),
                frames=float(statistics.median(a[2] for a in r)), n_subjects=len(ids),
                z_lo_mm=float(np.percentile([a[3] for a in r], 2)), z_hi_mm=float(np.percentile([a[4] for a in r], 98)))


def plan(args, ids: list[str], count_decoder: bool, slices_from_cohort: bool = True) -> dict:
    """The grid configuration and sizing record for the cohort ids: the box from their geometry; the budget (--params,
    else --param-fraction of a typical subject's voxels) holds the grid -- and with count_decoder (single subject: the
    decoder is the subject's own) the decoder too, sized first (--mlp-width, or auto). Returns the record stored in
    config.json ('size'; its 'grid' rebuilds the GridConfig)."""
    if args.frames != "ed":
        raise SystemExit("feature grids: 3D grids of the ED frame only (--frames ed)")
    from implicit_baselines.shared import subjects as subjects_lib
    st = cohort_geometry(args.data_dir, ids, args.frames, args.workers)
    radius = float(subjects_lib.prep_config(args.data_dir)["prep"]["crop_radius_mm"])
    slices = (args.size_slices if args.size_slices is not None
              else st["median_slices"] if slices_from_cohort else sizing.DEFAULT_SLICES)
    voxels = st["px_per_slice"] * slices * st["frames"]
    budget, source = sizing.budget_of(args, voxels)
    margin = 2 * FWHM_TO_SIGMA * args.psf_thickness_mm if args.psf_samples > 0 else 0.0
    lo = (-1.0, -1.0, (st["z_lo_mm"] - margin) / Z_SCALE_MM)
    hi = (1.0, 1.0, (st["z_hi_mm"] + margin) / Z_SCALE_MM)
    cfg = GridConfig(features=args.grid_features, coords=args.grid_coords, box_lo=lo, box_hi=hi,
                     mlp_width=args.mlp_width or AUTO_WIDTHS[-1], mlp_depth=args.mlp_depth,
                     mlp_activation=args.mlp_activation, mlp_omega=args.mlp_omega, coord_freqs=args.mlp_coord_freqs,
                     init_std=args.grid_init_std, seed=args.model_seed)
    n_dec = 0
    if count_decoder:
        if args.mlp_width is None:                        # auto: the widest decoder within AUTO_SHARE of the budget
            fits = [w for w in AUTO_WIDTHS if mlp_params(replace(cfg, mlp_width=w)) <= AUTO_SHARE * budget]
            cfg = replace(cfg, mlp_width=fits[0] if fits else AUTO_WIDTHS[-1])
        n_dec = mlp_params(cfg)
        if n_dec >= budget:
            raise SystemExit(f"decoder {n_dec} params >= the budget {budget:.0f}: lower --mlp-width / --mlp-depth")
    grid_budget = budget - n_dec
    side = math.sqrt(math.pi) * radius if cfg.coords == "disc" else 2 * radius   # disc: the concentric map's square,
    ext_mm = (side, side, (hi[2] - lo[2]) * Z_SCALE_MM)                         # a cell's area-equivalent side
    if args.grid_levels > 1:
        levels = solve_levels(grid_budget, args.grid_features, args.grid_levels, ext_mm,
                              z_scales=Z_SCALES if cfg.coords == "disc" else (1.0,))
    else:
        levels = (solve_resolution(grid_budget, args.grid_features, ext_mm, args.grid_max_aspect),)
    cfg = replace(cfg, levels=levels)
    n = cfg.grid_params + n_dec
    return dict(width_from=source, param_fraction=budget / voxels, compr_label=getattr(args, "compr_label", None),
                px_per_slice=st["px_per_slice"], slices=slices,
                slices_from=("--size-slices" if args.size_slices is not None
                             else "cohort median" if slices_from_cohort else "default"),
                frames=st["frames"], cohort_subjects=st["n_subjects"], voxels=voxels, budget=budget, params=n,
                params_over_voxels=n / voxels, grid_params=cfg.grid_params, decoder_params=mlp_params(cfg),
                decoder_counted=count_decoder, radius_mm=radius, z_range_mm=[st["z_lo_mm"], st["z_hi_mm"]],
                grid=asdict(cfg))


def describe_size(size: dict) -> str:
    cfg = GridConfig.from_dict(size["grid"])
    head = (f"--params {size['budget']:.0f} given" if size["width_from"] == "--params"
            else f"{100 * size['param_fraction']:g} % of {size['voxels'] / 1e3:.0f} k voxels")
    what = ("grid + the subject's decoder" if size["decoder_counted"] else "one subject's grid; the shared decoder "
            "not counted")
    return (f"size: {head} ({size['px_per_slice']:.0f} px/slice x {size['slices']:g} slices, "
            f"{size['cohort_subjects']} subjects; budget = {what}) -> {describe(cfg, size['radius_mm'])}; "
            f"{size['params']} params = {100 * size['params_over_voxels']:.2f} % of a typical subject; box z "
            f"[{cfg.box_lo[2]:.2f}, {cfg.box_hi[2]:.2f}] (cohort region z {size['z_range_mm'][0]:.0f} .. "
            f"{size['z_range_mm'][1]:.0f} mm + PSF)")


class SubjectField(nn.Module):
    """One subject's network: its own grid and decoder, both trained;
    forward(x (N, 4)) -> (N,)."""

    def __init__(self, cfg: GridConfig):
        super().__init__()
        self.cfg = cfg
        self.decoder = GridDecoder(cfg)
        g = torch.Generator().manual_seed(cfg.seed + 2)
        self.grid = nn.Parameter(torch.randn(cfg.grid_params, generator=g) * cfg.init_std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.grid[None], x[None])[0]
