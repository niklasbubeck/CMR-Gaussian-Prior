"""
The original `train()` (gaussian_fitting.train) for one SAX stack. Every line not marked CHANGED / ADDED is the
original. The configuration is the original `TrainConfig` with new defaults (the settings chosen for SAX stacks,
2026-11-04; the original values are in the comment next to each) plus these switches:

    use_psf           render through the slice-profile PSF of the repository's convention (cardiac_eval.psf: FWHM
                      psf_inplane_fwhm_px pixels in-plane, psf_thickness_mm along the slice normal), applied
                      analytically (field.py). On by default, like every method here; off only for debugging /
                      ablations (point samples at the voxel centres)
    additive          the render mode: False = 'pou', the normalised mixture (partition of unity, the original);
                      True = 'additive', the plain sum
    amp               mixed precision as the original (True) or fp32 throughout (False, the default since 2026-11-13)
    compile           torch.compile the field: 'on', 'off' or 'auto' (on when Triton is installed; off disables the
                      original's compiled Mahalanobis kernel too, so the fitter runs where Triton is missing)
    knn_type          the original's FAISS indexes ('structured_voronoi', 'voronoi', 'knn': GPU FAISS) or 'torch'
                      (exact, knn_torch.py) -- the automatic fallback when GPU FAISS is not installed
    save_checkpoints  the original's every-`saving_rate` step: full-volume PSNR, state_dict, PyG graph (needs
                      torch_geometric). Off = none of that is computed or written.
    track_every       ADDED: full-volume PSNR every N epochs for the training curve, timed separately (0 = off)
    lr_scale, lr_final_factor, warmup_steps
                      ADDED: every group's lr x lr_scale; linear warm-up over warmup_steps, then cosine (or
                      exponential) decay to lr_final_factor x its initial lr (relative_lr_factor; None = the original
                      schedulers with the absolute scheduler_eta_min)
    region_reg, region_margin_mm
                      ADDED: keeps the Gaussians near the sampling region -- region_reg x mean_n relu(d_n - margin)^2,
                      d_n the exact distance (mm) of mean n from the nearest fitted voxel (RegionDistance), margin default
                      half the slice spacing (between two slices is free); added to the loss in fp32. The count of
                      Gaussians beyond the margin is reported whatever the weight (history['outside'])
    init, additive_init_iters
                      ADDED: the initialisation -- 'pou', the original (seeds by gradient and intensity, intensities
                      = the image at the centres); 'additive', for the plain sum (seeds only where the image is
                      bright, amplitudes by non-negative least squares: field.initialize_parameters_additive);
                      'auto' = by the render mode

and three arguments of fit_stack: `region`, a voxel mask (e.g. SAX_region; minus held-out slices). Given, only the
voxels inside it exist for the fit: the seeds of the initialisation, the voxels sampled for the loss, the neighbour
cache, the bounds of the neighbour index and every PSNR. `on_eval(step, field, fit_seconds)` at the `eval_steps`
(0 = before the first step): the caller's evaluation (fit.py: cardiac_eval's metrics, images, W&B), timed apart and
excluded from fit_seconds.

Inputs: the stack in world coordinates (voxel centres through the affine) and intensities normalised to [0, 1]
(by the caller). Number of Gaussians: given directly instead of from `compression_factor`. PSNR (final, tracked):
over the fitted voxels, data range 1 (cardiac_eval's convention; the original used the stack's maximum).
"""

from __future__ import annotations

import contextlib
import importlib.util
import math
import time
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from gaussian_fitting import knn
from gaussian_fitting.train import TrainConfig as _OriginalTrainConfig, extract_pyg_data
from gaussian_fitting.visualization import save_visualization

from cardiac_eval.psf import PSF                                                                       # CHANGED
from cardiac_eval.sax import geometry as stack_geometry                                                 # ADDED
from .field import SAXGaussianIntensityField
from .knn_torch import TorchKNN                                                                         # ADDED

FAISS_GPU_TYPES = ('knn', 'voronoi', 'structured_voronoi')                                              # ADDED


def faiss_gpu_available() -> bool:                                                                      # ADDED
    try:
        import faiss
        return hasattr(faiss, 'StandardGpuResources') and torch.cuda.is_available()
    except ImportError:
        return False


def use_compile(cfg) -> bool:                                                                           # ADDED
    mode = str(cfg.compile).lower()
    if mode in ('on', 'true', '1'):
        return True
    if mode in ('off', 'false', '0'):
        return False
    return importlib.util.find_spec('triton') is not None and torch.cuda.is_available()


def psf_covariance_world(affine, cfg, kind: str = 'sax') -> torch.Tensor:                               # ADDED
    """(3, 3) slice profile in world mm of the stack with this affine (cardiac_eval.psf.PSF.covariance_mm)."""
    _, axes, spacing = stack_geometry(affine)
    return PSF(inplane_fwhm_px=cfg.psf_inplane_fwhm_px, thickness_mm=cfg.psf_thickness_mm,
               la_thickness_mm=cfg.psf_la_thickness_mm).covariance_mm(torch.as_tensor(axes), torch.as_tensor(spacing),
                                                                      kind)


@dataclass
class TrainConfig(_OriginalTrainConfig):
    # Defaults changed from the original TrainConfig (original value in brackets). Since 2026-11-05 the best
    # configuration of the hyperparameter sweep ("sweep D",
    # mean + PSF, 4 subjects, N = 1024 / 2048 / 4096). Since 2026-11-13 the lrs are 2 x sweep D's and decay to 1 % of
    # their start instead of 0 (local search on one subject, N = 1024, PoU + PSF: lr x {1, 2, 3, 4, 6, 8, 12, 16}
    # x floor {0, 0.3, 1, 3} %; x2-x4 +0.6 dB over sweep D, x2 best early and in LPIPS; x8 and up diverge to NaN).
    max_epochs: int = 3000                   # (1000)
    lr_mus: float = 0.39001                  # (0.1) mm per step; sweep D 0.195005
    lr_intensities: float = 0.02913          # (0.1); sweep D 0.014565
    lr_L_diag: float = 0.092426              # (0.1); sweep D 0.046213
    lr_L_offdiag: float = 0.002658           # (0.1); sweep D 0.001329
    scheduler_type: str = 'exponential'      # ('linear'); since 2026-11-14 (user) exponential decay to
    #                                          lr_final_factor; 'cosine', 'linear' and 'constant' as options
    scheduler_eta_min: float = 0.0           # (0.1) absolute floor, used only when lr_final_factor is None
    min_spatial_scale: float = 0.5           # (1.0) = GaussianIntensityField's own default
    max_spatial_scale: float = 40.0          # (20.0) = GaussianIntensityField's own default
    K: int = 32                              # (24) neighbours per voxel
    sample_prop: float = 0.2                 # (0.1) voxels per step
    # None = derived from the number of Gaussians N in fit_stack: nlist = round(sqrt(N)), nprobe = min(16, nlist),
    # K_candidates = min(256, N).
    voronoi_nlist: int | None = None         # (1024)
    voronoi_nprobe: int | None = None        # (32)
    K_candidates: int | None = None          # (256)

    num_gaussians: int = 4096                # ADDED: instead of compression_factor
    use_psf: bool = True                     # ADDED (CHANGED 2026-11-10: on by default, the repository's convention)
    psf_thickness_mm: float = 8.0            # ADDED: SAX slice thickness (cardiac_eval.psf)
    psf_la_thickness_mm: float = 6.0         # ADDED: long-axis slice thickness (rendering LA views)
    psf_inplane_fwhm_px: float = 1.0         # ADDED: in-plane FWHM in pixels (cardiac_eval.psf)
    additive: bool = False                   # ADDED: render mode, False = 'pou' (normalised mixture), True = 'additive'
    save_checkpoints: bool = True            # ADDED (True = the original behaviour)
    track_every: int = 0                     # ADDED
    print_every: int = 100                   # ADDED: progress line (loss.item(): a synchronisation) every N steps
    #                                          (the original: 10); 0 = none, the fastest
    amp: bool = False                        # ADDED: False = fp32 (no autocast, no GradScaler; since 2026-11-13 the
    #                                          default: no PSNR gain, slower, and the GradScaler rules out the CUDA
    #                                          graph); True = the original's mixed precision
    compile: str = 'auto'                    # ADDED: 'on' / 'off' / 'auto' (on with Triton)
    lr_scale: float = 1.0                    # ADDED: multiplies every group's initial lr
    lr_final_factor: float | None = 0.01     # ADDED: decay each group to this fraction of its initial lr (cosine or
    #                                          exponential); None = the original absolute scheduler_eta_min (sweep D: 0)
    warmup_steps: int = 0                    # ADDED: linear warm-up from 1 / warmup_steps to the initial lr
    init: str = 'image'                      # ADDED: 'image' = from the image, by the render mode (pou: the original
    #                                          initialisation, additive: field.py initialize_parameters_additive) or
    #                                          'random' (image-free: initialize_parameters_random); legacy configs:
    #                                          'auto' = 'image', 'pou' / 'additive' = that image-based variant
    random_init_scale: float = 0.5           # ADDED: --init random: sigma = this x the 3-nearest-means distance
    #                                          (0.5: best of 0.25-4 in the 2026-11-17 search, 12 %, 5 val subjects)
    random_init_offdiag: float = 0.0         # ADDED: --init random: off-diagonal L entries, x N(0, 1) x diagonal
    #                                          (0.1-1: no gain, the long-axis PSNR drops at 1)
    random_init_norm: bool = True            # ADDED: --init random, additive: intensities / the mean overlap
    additive_init_iters: int = 10            # ADDED: ISRA iterations of the additive initialisation's amplitudes
    region_reg: float = 0.0                  # ADDED: weight of the region penalty, region_reg x mean over the
    #                                          Gaussians of relu(d - margin)^2 (mm^2), d = distance of the mean from
    #                                          the nearest fitted voxel (RegionDistance); 0 = off
    region_margin_mm: float | None = None    # ADDED: free distance of that penalty; None = half the slice spacing
    batch_voxels: int | None = None          # ADDED: fixed voxels per step instead of sample_prop x fitted voxels
    #                                          (e.g. 4096, the INR baselines' batch); None = sample_prop
    aniso_reg: float = 0.0                   # ADDED: weight of the anisotropy penalty, aniso_reg x mean over the
    #                                          Gaussians of relu(log(sigma_max / sigma_min) - log(max_aniso))^2
    #                                          (their own covariance, before the PSF); 0 = off
    max_aniso: float = 8.0                   # ADDED: free axis ratio of that penalty
    aniso_method: str = 'auto'               # ADDED: its eigenvalues: 'eigh' (torch.linalg.eigvalsh), 'closed'
    #                                          (sym3_extreme_eigs) or 'auto' = closed when compiled, else eigh
    compile_psf: bool = True                 # ADDED: with compilation, also trace the closed-form PSF (observed())
    cuda_graph: str = 'auto'                 # ADDED: capture the training step as one CUDA graph and replay it:
    #                                          'on', 'off' or 'auto' (on with CUDA and amp off: GradScaler syncs)


def _resolve(cfg: TrainConfig) -> TrainConfig:
    """ADDED: fill the N-dependent defaults (None) of the neighbour index."""
    from dataclasses import replace
    N = cfg.num_gaussians
    nlist = cfg.voronoi_nlist if cfg.voronoi_nlist is not None else max(1, round(math.sqrt(N)))
    return replace(cfg, voronoi_nlist=nlist,
                   voronoi_nprobe=cfg.voronoi_nprobe if cfg.voronoi_nprobe is not None else min(16, nlist),
                   K_candidates=cfg.K_candidates if cfg.K_candidates is not None else min(256, N))


class RegionDistance:                                                                                    # ADDED
    """Distance (mm) from world points to the nearest fitted voxel centre, differentiable in the points: the
    nearest voxel is found without gradient (chunked torch.cdist, N x M distances), then d = |x - c_nearest|, whose
    gradient is the unit vector from that voxel to x. In training the nearest voxels are refreshed with the
    neighbour index (every knn_update_rate steps) and reused in between; reports are exact."""

    def __init__(self, coords: torch.Tensor, chunk: int = 256):
        self.c, self.chunk = coords.detach().float(), chunk
        self.nn = None

    @torch.no_grad()
    def nearest(self, x: torch.Tensor) -> torch.Tensor:
        """Index of the nearest voxel of each point (N,)."""
        return torch.cat([torch.cdist(x[i:i + self.chunk].detach().float(), self.c).argmin(1)
                          for i in range(0, len(x), self.chunk)])

    def __call__(self, x: torch.Tensor, cached: bool = False) -> torch.Tensor:
        """cached: reuse the nearest voxels of the last refresh() (training: refreshed with the neighbour index,
        the means move little in between); else exact."""
        nn = self.nn if cached and self.nn is not None and len(self.nn) == len(x) else self.nearest(x)
        return torch.linalg.norm(x.float() - self.c[nn], dim=-1)

    def refresh(self, x: torch.Tensor) -> None:
        nn = self.nearest(x)
        if self.nn is not None and self.nn.shape == nn.shape:
            self.nn.copy_(nn)                                               # in place: a captured graph reads it
        else:
            self.nn = nn


def log_aniso(field, P: torch.Tensor | None = None, exact: bool = False) -> torch.Tensor:                 # ADDED
    """log(sigma_max / sigma_min) of every Gaussian's own covariance (N,): half the log of the precision's
    eigenvalue ratio. P: the precisions (N, 3, 3) if already computed this step (field.last_precision), else built.
    exact: torch.linalg.eigvalsh (reports; it synchronises); else the closed-form eigenvalues of sym3_extreme_eigs
    (the training penalty: elementwise, no synchronisation)."""
    with torch.autocast(field.mus.device.type, enabled=False):
        P = (field.get_precision_matrices() if P is None else P).float()
        if exact:
            lam = torch.linalg.eigvalsh(P).clamp_min(1e-12)
            return 0.5 * (lam[:, -1].log() - lam[:, 0].log())
        lo, hi = sym3_extreme_eigs(P)
        return 0.5 * (hi.log() - lo.log())


def sym3_extreme_eigs(A: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:                            # ADDED
    """Smallest and largest eigenvalue (N,) of symmetric positive definite 3 x 3 matrices (N, 3, 3), closed form
    (trigonometric solution of the characteristic cubic) in float64: elementwise, no synchronisation. The smallest
    is taken as det A / (lambda_max lambda_mid), free of the cancellation of the direct formula for needle-like
    Gaussians. Nearly isotropic matrices (spread below 1e-12 of the mean eigenvalue) return equal eigenvalues, and
    their gradient does not pass through the (singular) cubic: double torch.where, so no inf x 0 = nan."""
    A = A.double()
    q = A.diagonal(dim1=1, dim2=2).sum(-1) / 3
    Bq = A - q[:, None, None] * torch.eye(3, dtype=A.dtype, device=A.device)
    p2 = (Bq * Bq).sum((1, 2)) / 6
    ok = p2 > 1e-24 * q * q
    p = torch.where(ok, p2, torch.ones_like(p2)).sqrt()
    B = Bq / p[:, None, None]
    detB = (B[:, 0, 0] * (B[:, 1, 1] * B[:, 2, 2] - B[:, 1, 2] * B[:, 2, 1])
            - B[:, 0, 1] * (B[:, 1, 0] * B[:, 2, 2] - B[:, 1, 2] * B[:, 2, 0])
            + B[:, 0, 2] * (B[:, 1, 0] * B[:, 2, 1] - B[:, 1, 1] * B[:, 2, 0]))
    phi = torch.acos((detB / 2).clamp(-1 + 1e-12, 1 - 1e-12)) / 3
    hi = q + 2 * p * torch.cos(phi)
    lo_direct = q + 2 * p * torch.cos(phi + 2 * math.pi / 3)
    mid = 3 * q - hi - lo_direct
    detA = (A[:, 0, 0] * (A[:, 1, 1] * A[:, 2, 2] - A[:, 1, 2] * A[:, 2, 1])
            - A[:, 0, 1] * (A[:, 1, 0] * A[:, 2, 2] - A[:, 1, 2] * A[:, 2, 0])
            + A[:, 0, 2] * (A[:, 1, 0] * A[:, 2, 1] - A[:, 1, 1] * A[:, 2, 0]))
    lo = detA / (hi * mid).clamp_min(1e-300)
    return (torch.where(ok, lo, q).clamp_min(1e-300).float(), torch.where(ok, hi, q).clamp_min(1e-300).float())


def region_margin(cfg, affine: torch.Tensor) -> float:                                                  # ADDED
    """The free distance of the region penalty: cfg.region_margin_mm, None = half the SAX slice spacing."""
    if cfg.region_margin_mm is not None:
        return float(cfg.region_margin_mm)
    return 0.5 * float(torch.linalg.norm(affine[:3, 2]))


def relative_lr_factor(step: int, cfg: TrainConfig) -> float:                                       # ADDED
    """The lr multiplier of every group at `step` (lr_final_factor / warmup_steps): linear warm-up, then cosine or
    exponential (geometric) or linear decay from 1 to lr_final_factor over the remaining steps, or constant."""
    r = 0.0 if cfg.lr_final_factor is None else cfg.lr_final_factor
    W, T = cfg.warmup_steps, cfg.max_epochs
    if step < W:
        return (step + 1) / W
    p = min(1.0, (step - W) / max(1, T - W))
    if cfg.scheduler_type == 'exponential':
        if r <= 0:
            raise ValueError('exponential decay needs lr_final_factor > 0')
        return r ** p
    if cfg.scheduler_type == 'linear':                                  # straight line 1 -> lr_final_factor
        return r + (1.0 - r) * (1.0 - p)
    if cfg.scheduler_type == 'constant':                                # the initial lr throughout (after warm-up)
        return 1.0
    if cfg.scheduler_type != 'cosine':
        raise ValueError(f"lr_final_factor / warmup_steps support cosine, exponential, linear and constant, "
                         f"not {cfg.scheduler_type}")
    return r + (1.0 - r) * 0.5 * (1.0 + math.cos(math.pi * p))


INIT_METHODS = ('image', 'random')                                                                       # ADDED


def init_method(cfg) -> str:                                                                            # ADDED
    """The initialisation cfg.init stands for: 'random', or the image-based one -- 'additive' for the plain sum,
    'pou' (the original) for the partition of unity. Legacy values: 'auto' = 'image'; 'pou' / 'additive' as named."""
    init = 'image' if cfg.init == 'auto' else cfg.init
    if init == 'image':
        return 'additive' if cfg.additive else 'pou'
    if init in ('random', 'pou', 'additive'):
        return init
    raise ValueError(f"Unknown init: {cfg.init} ({' | '.join(INIT_METHODS)})")


def initialise(gs, cfg, img_tensor: torch.Tensor, affine: torch.Tensor,                                 # ADDED
               region: torch.Tensor | None) -> None:
    """Set the field's parameters before fitting (both trainers): init_method(cfg)."""
    init = init_method(cfg)
    if init == 'random':                     # intensities uniform in the image's range (over the region)
        vals = img_tensor[:, region.to(img_tensor.device).bool()] if region is not None else img_tensor
        gs.initialize_parameters_random(img_tensor.shape[1:], affine, region,
                                        intensity_range=(float(vals.min()), float(vals.max())),
                                        scale_factor=cfg.random_init_scale, offdiag=cfg.random_init_offdiag,
                                        normalize_additive=cfg.random_init_norm, k=cfg.K)
    elif init == 'additive':
        gs.initialize_parameters_additive(img_tensor, affine, region, iters=cfg.additive_init_iters, k=cfg.K)
    else:
        gs.initialize_parameters_from_stack(img_tensor, affine, region)


def fit_stack(subject_out_dir: Path, img_tensor: torch.Tensor, affine, cfg: TrainConfig, device: torch.device,
              log_plots: bool = False, log_images: bool = False, region: torch.Tensor | None = None,
              on_eval=None, eval_steps=()) -> dict:
    """The original train(), building its model from the stack.                                        # CHANGED

    Args:
        img_tensor: (C, X, Y, S) on [0, 1], NIfTI voxel order.
        affine:     (4, 4) voxel -> world (mm).
        region:     optional (X, Y, S) bool mask; only the voxels inside it are fitted (see the module docstring).
        on_eval:    optional on_eval(step, field, fit_seconds) at the steps in eval_steps (0: before training).
    Returns: dict(gs, gs_raw, coords, knn_cache, knn_index, final_psnr, fit_seconds, history, cfg); coords /
    knn_cache of the fitted voxels.
    """
    affine = torch.as_tensor(affine, dtype=torch.float32, device=device)                                # ADDED
    spatial_shape = img_tensor.shape[1:]
    grid_axes = [torch.arange(s, device=device) for s in spatial_shape]
    coords_voxel = torch.stack(torch.meshgrid(*grid_axes, indexing='ij'), dim=-1).float()
    coords_voxel_flat = coords_voxel.view(-1, 3) @ affine[:3, :3].T + affine[:3, 3]                  # CHANGED: world mm
    keep = region.to(device).flatten().bool() if region is not None else None                          # ADDED
    if keep is not None:                                                                                # ADDED
        coords_voxel_flat = coords_voxel_flat[keep]

    psf = (psf_covariance_world(affine.cpu().numpy(), cfg).to(device) if cfg.use_psf else None)        # ADDED
    gs = SAXGaussianIntensityField(                                                                     # CHANGED
        num_gaussians=cfg.num_gaussians, in_dim=3, out_dim=img_tensor.shape[0],
        coord_bounds=(coords_voxel_flat.min(0).values.cpu(), coords_voxel_flat.max(0).values.cpu()),
        min_spatial_scale=cfg.min_spatial_scale, max_spatial_scale=cfg.max_spatial_scale,
        use_psf=cfg.use_psf, psf_cov=psf, additive=cfg.additive).to(device)

    t0 = time.time()
    initialise(gs, cfg, img_tensor, affine, region)                                                     # CHANGED

    img_flat = img_tensor.permute(*range(1, img_tensor.ndim), 0).reshape(-1, gs.out_dim)
    if keep is not None:                                                                                # ADDED
        img_flat = img_flat[keep]

    num_voxels = coords_voxel_flat.shape[0]
    K = cfg.K
    cfg = _resolve(cfg)                                                                                 # ADDED
    batch_size = (min(int(cfg.batch_voxels), num_voxels) if cfg.batch_voxels                            # CHANGED
                  else int(num_voxels * cfg.sample_prop))
    print("Batch size: ", batch_size)

    if cfg.knn_type in FAISS_GPU_TYPES and not faiss_gpu_available():                                   # ADDED
        print(f"knn_type {cfg.knn_type!r} needs GPU FAISS, not installed here: exact torch kNN instead")
        cfg = replace(cfg, knn_type='torch')
    if cfg.knn_type == "torch":                                                                         # ADDED
        knn_index = TorchKNN(K, dim=3, device=device)
    elif cfg.knn_type == "knn":                                                                         # CHANGED: elif
        knn_index = knn.FaissKNN(K, dim=3, device=device)
    elif cfg.knn_type == "voronoi":
        knn_index = knn.VoronoiFAISSKNN(K, dim=3, device=device,
                                        nlist=cfg.voronoi_nlist,
                                        nprobe=cfg.voronoi_nprobe)
    elif cfg.knn_type == "structured_voronoi":
        knn_index = knn.StructuredVoronoiFAISSKNN(K, dim=3,
                                                  range_min=gs.coord_min, range_max=gs.coord_max,
                                                  spacing=(gs.coord_max - gs.coord_min) / torch.tensor(
                                                      cfg.deform_control_points_per_dim),
                                                  nlist=cfg.voronoi_nlist,
                                                  nprobe=cfg.voronoi_nprobe,
                                                  k_candidates=cfg.K_candidates, device=device)
    else:
        raise ValueError(f"Unknown knn type: {cfg.knn_type}")

    knn_index.build(gs.mus)
    knn_cache_flat = knn_index.query_via_chunks(coords_voxel_flat)

    region_dist = RegionDistance(coords_voxel_flat)                                                     # ADDED
    margin = region_margin(cfg, affine)
    field_mus = gs.mus                                                                                  # ADDED

    def outside() -> int:                                                                               # ADDED
        with torch.no_grad():
            return int((region_dist(field_mus) > margin).sum())
    print(f"Region penalty: weight {cfg.region_reg:g}, margin {margin:.1f} mm; Gaussians beyond it at the start: "
          f"{outside()}")

    gs_raw = gs                                                                                         # ADDED
    compiled = use_compile(cfg)                                                                         # ADDED
    gs.compile_psf = compiled and cfg.compile_psf                                                       # ADDED
    if compiled:                                                                                        # CHANGED: switch
        gs = torch.compile(gs, mode="default")
    # ADDED: the anisotropy penalty of the step's precisions -- eager: eigvalsh (fewest kernels); compiled: the
    # closed form, compiled itself (~60 elementwise ops fused; eager it doubled the kernels per step, 449 -> 960)
    graph_mode = str(cfg.cuda_graph).lower()
    use_graph = torch.device(device).type == 'cuda' and (graph_mode in ('on', 'true', '1')
                                                         or (graph_mode == 'auto' and not cfg.amp))
    if use_graph and cfg.amp:
        raise ValueError("cuda_graph='on' needs amp off (the GradScaler synchronises every step)")
    method = cfg.aniso_method if cfg.aniso_method != 'auto' else ('closed' if compiled or use_graph else 'eigh')
    if use_graph and method == 'eigh' and cfg.aniso_reg > 0:
        raise ValueError("aniso_method='eigh' synchronises and cannot be captured: use 'closed' with cuda_graph")
    log_max_aniso = math.log(cfg.max_aniso)

    def aniso_penalty(P):
        with torch.autocast(P.device.type, enabled=False):
            P = P.float()
            if method == 'eigh':
                lam = torch.linalg.eigvalsh(P).clamp_min(1e-12)
                lo, hi = lam[:, 0], lam[:, -1]
            else:
                lo, hi = sym3_extreme_eigs(P)
            return F.relu(0.5 * (hi.log() - lo.log()) - log_max_aniso).pow(2).mean()
    if compiled and method == 'closed':
        aniso_penalty = torch.compile(aniso_penalty)
    # ADDED: without compilation the original's @torch.compile Mahalanobis kernel runs eagerly too
    no_compile = contextlib.nullcontext() if compiled else torch._dynamo.config.patch(disable=True)
    no_compile.__enter__()

    def lr0(v):                                                                                         # ADDED
        # graphed: device tensors (the captured fused Adam reads them; the scheduler fills them in place)
        v = cfg.lr_scale * v
        return torch.tensor(v, dtype=torch.float32, device=device) if use_graph else v

    param_groups = [
        {'params': [gs.mus], 'lr': lr0(cfg.lr_mus), 'name': 'mus'},                                    # CHANGED: x lr_scale
        {'params': [gs.raw_intensities], 'lr': lr0(cfg.lr_intensities), 'name': 'intensities'},
        {'params': [gs.L_diag], 'lr': lr0(cfg.lr_L_diag), 'name': 'L_diag'},
        {'params': [gs.L_offdiag], 'lr': lr0(cfg.lr_L_offdiag), 'name': 'L_offdiag'}
    ]
    # CHANGED (speed): the fused CUDA Adam -- one kernel for all groups instead of per-group foreach kernels, and no
    # GradScaler found_inf .item() synchronisation (fused optimizers take found_inf as a tensor)
    optimizer = torch.optim.Adam(param_groups, fused=torch.device(device).type == 'cuda', capturable=use_graph)

    if cfg.lr_final_factor is not None or cfg.warmup_steps > 0:                                         # ADDED
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: relative_lr_factor(s, cfg))
    elif cfg.scheduler_type == 'cosine':                                                                # CHANGED: elif
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.max_epochs, eta_min=cfg.scheduler_eta_min
        )
    elif cfg.scheduler_type == 'exponential':
        scheduler = torch.optim.lr_scheduler.ExponentialLR(
            optimizer, gamma=cfg.scheduler_gamma
        )
    elif cfg.scheduler_type == 'linear':
        max_initial_lr = max([float(group['lr']) for group in optimizer.param_groups])               # CHANGED: float()
        end_factor = cfg.scheduler_eta_min / max_initial_lr
        scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=1.0, end_factor=end_factor, total_iters=cfg.max_epochs
        )
    else:
        raise ValueError(f"Unsupported scheduler type: {cfg.scheduler_type}")

    scaler = torch.amp.GradScaler('cuda', enabled=cfg.amp)                                             # CHANGED: switch
    loss_fn = torch.nn.MSELoss()

    loss = torch.full((1,), 0.0)

    epochs_list = []
    loss_list = []
    psnr_epochs = []
    psnr_list = []
    max_img_val = 1.0                                       # CHANGED: data range 1 (cardiac_eval; was img_tensor.max())

    history = {'epoch': [], 'loss': [], 'psnr_epoch': [], 'psnr': []}                                   # ADDED
    track_seconds = 0.0                                                                                 # ADDED
    eval_steps = set(int(s) for s in eval_steps)                                                        # ADDED

    def evaluate_at(step):                                                                              # ADDED
        nonlocal track_seconds
        torch.cuda.synchronize(); te = time.time()
        gs_raw.eval()
        on_eval(step, gs_raw, te - t0 - track_seconds)
        gs_raw.train()
        torch.cuda.synchronize(); track_seconds += time.time() - te

    if on_eval is not None and 0 in eval_steps:                                                        # ADDED
        evaluate_at(0)

    def full_psnr():                                                                                    # ADDED (the original's chunked evaluation)
        mse_sum = 0.0
        gs.eval()
        with torch.no_grad():
            for i in range(0, num_voxels, 500_000):
                end = min(i + 500_000, num_voxels)
                with torch.amp.autocast('cuda', enabled=cfg.amp):
                    pred = gs(coords_voxel_flat[i:end], knn_cache_flat[i:end])
                    mse_sum += F.mse_loss(pred, img_flat[i:end], reduction='sum').item()
        gs.train()
        full_mse = mse_sum / num_voxels
        return 10 * math.log10((max_img_val ** 2) / full_mse) if full_mse > 0 else 100.0

    # ADDED: one optimisation step as a function of fixed tensors (coordinates, targets, neighbour cache and region
    # cache, both refreshed in place), so it can be captured as one CUDA graph and replayed (cuda_graph): one launch
    # per step instead of hundreds. Eager steps run the same function.
    loss_hist = torch.zeros(cfg.max_epochs, device=device)                                              # ADDED

    def step_body():
        # CHANGED (speed): uniform sampling with replacement (one randint kernel) instead of a full randperm of
        # every fitted voxel per step; duplicates within a batch are rare (batch << voxels) and harmless
        rand_indices = torch.randint(num_voxels, (batch_size,), device=device)
        batch_coords = coords_voxel_flat[rand_indices]
        batch_target_vals = img_flat[rand_indices]
        batch_knn = knn_cache_flat[rand_indices]
        with torch.amp.autocast('cuda', enabled=cfg.amp):
            pred_intensities = gs(batch_coords, batch_knn)
            loss = loss_fn(pred_intensities, batch_target_vals)
        total = loss
        if cfg.region_reg > 0:                                                                          # fp32
            total = total.float() + cfg.region_reg * F.relu(region_dist(field_mus, cached=True) - margin).pow(2).mean()
        if cfg.aniso_reg > 0:                                                                           # fp32
            P_step = getattr(gs_raw, 'last_precision', None)            # this step's, from the forward pass
            total = total.float() + cfg.aniso_reg * aniso_penalty(P_step if P_step is not None
                                                                  else gs_raw.get_precision_matrices())
        return loss, total

    graph, graph_loss, GRAPH_WARMUP = None, None, 3
    side = torch.cuda.Stream() if use_graph else None
    print(f"Training step: {'one CUDA graph (after %d eager warm-up steps)' % GRAPH_WARMUP if use_graph else 'eager'}"
          f"{', compiled' if compiled else ''}; anisotropy eigenvalues: {method}")

    for epoch in range(cfg.max_epochs):
        if epoch > 0 and epoch % cfg.knn_update_rate == 0:
            index_timer = time.time()
            knn_index.build(gs.mus.data.detach())
            knn_cache_flat.copy_(knn_index.query_via_chunks(coords_voxel_flat))                        # CHANGED: in place
            if cfg.print_every and epoch % cfg.print_every == 0:                                       # CHANGED: switch
                print(f'Epoch {epoch}: Rebuilt index for {coords_voxel_flat.shape[0]} centers in '
                      f'{time.time() - index_timer:.2f}s')

        if cfg.region_reg > 0 and epoch % cfg.knn_update_rate == 0:                                    # ADDED
            region_dist.refresh(field_mus)                                  # in place: the graph reads it

        if use_graph and epoch >= GRAPH_WARMUP:                                                         # ADDED
            if graph is None:                                               # capture once (records, runs nothing)
                torch.cuda.synchronize()
                optimizer.zero_grad(set_to_none=True)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    graph_loss, graph_total = step_body()
                    graph_total.backward()
                    optimizer.step()
            graph.replay()
            loss = graph_loss
        else:
            if use_graph:                                                   # warm-up on a side stream (capture recipe)
                side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side) if use_graph else contextlib.nullcontext():
                optimizer.zero_grad(set_to_none=True)
                loss, total = step_body()
                scaler.scale(total).backward()                                                          # CHANGED: + penalty
                scaler.step(optimizer)
                scaler.update()
            if use_graph:
                torch.cuda.current_stream().wait_stream(side)
        scheduler.step()

        history['epoch'].append(epoch); loss_hist[epoch] = loss.detach().reshape(())                    # ADDED

        if cfg.print_every and epoch % cfg.print_every == 0:                                            # CHANGED: every 10
            print(f"Epoch {epoch:03d} | Time: {time.time() - t0:.2f}s | "                              # -> print_every
                  f"Loss: {loss.item():.4f} | LR: {optimizer.param_groups[0]['lr']:.2e}")

        if cfg.track_every and (epoch % cfg.track_every == 0 or epoch == cfg.max_epochs - 1):           # ADDED
            torch.cuda.synchronize(); tt = time.time()
            history['psnr_epoch'].append(epoch); history['psnr'].append(full_psnr())
            torch.cuda.synchronize(); track_seconds += time.time() - tt

        if on_eval is not None and epoch + 1 in eval_steps:                                             # ADDED
            evaluate_at(epoch + 1)                          # after epoch + 1 optimiser steps

        is_plot_step = log_plots and (epoch > 0 and epoch % cfg.logging_rate == 0)
        is_saving_step = cfg.save_checkpoints and (epoch > 0 and epoch % cfg.saving_rate == 0)          # CHANGED: switch

        if log_plots:
            epochs_list.append(epoch)
            loss_list.append(loss.item())

        if is_plot_step or is_saving_step:
            mse_sum = 0.0
            chunk_size = 500_000
            gs.eval()
            with torch.no_grad():
                for i in range(0, num_voxels, chunk_size):
                    end = min(i + chunk_size, num_voxels)
                    b_coords = coords_voxel_flat[i:end]
                    b_knn = knn_cache_flat[i:end]
                    b_targets = img_flat[i:end]

                    with torch.amp.autocast('cuda', enabled=cfg.amp):
                        pred = gs(b_coords, b_knn)
                        mse_sum += F.mse_loss(pred, b_targets, reduction='sum').item()
            gs.train()

            full_mse = mse_sum / num_voxels
            intermediate_psnr = 10 * math.log10((max_img_val ** 2) / full_mse) if full_mse > 0 else 100.0

            # Step directory is created once if needed for state dict, graph, or images
            step_dir = subject_out_dir / str(epoch)
            if is_saving_step:
                step_dir.mkdir(parents=True, exist_ok=True)

            if is_plot_step:
                psnr_epochs.append(epoch)
                psnr_list.append(intermediate_psnr)
                print(f"--> Intermediate Full Volume PSNR: {intermediate_psnr:.2f} dB")

                fig, ax1 = plt.subplots(figsize=(10, 6))
                ax1.set_xlabel('Epoch')
                ax1.set_ylabel('Batch MSE Loss', color='tab:red')
                ax1.plot(epochs_list, loss_list, color='tab:red', alpha=0.8, label='Train Loss')
                ax1.tick_params(axis='y', labelcolor='tab:red')
                ax1.set_yscale('log')

                ax2 = ax1.twinx()
                ax2.set_ylabel('Full Volume PSNR (dB)', color='tab:blue')
                ax2.plot(psnr_epochs, psnr_list, color='tab:blue', marker='o', linewidth=2, label='PSNR')
                ax2.tick_params(axis='y', labelcolor='tab:blue')

                plt.title('Training Metrics over Epochs')
                fig.tight_layout()
                fig.savefig(subject_out_dir / 'metrics_plot.png')
                plt.close(fig)

            if is_saving_step:
                print(f"--> Saving intermediate representation at step {epoch}")
                torch.save(gs.state_dict(), step_dir / "learned_params.pth")

                pyg_data = extract_pyg_data(gs, k_graph=cfg.k_graph, psnr=intermediate_psnr)
                torch.save(pyg_data, step_dir / "graph_data.pt")

                if log_images:
                    save_visualization(gs, img_tensor, knn_index, epoch, step_dir, device)

    print(f"Training complete in {time.time() - t0:.2f}s.")
    torch.cuda.synchronize()                                                                            # ADDED
    fit_seconds = time.time() - t0 - track_seconds                                                      # ADDED

    mse_sum = 0.0
    chunk_size = 500_000
    gs.eval()
    with torch.no_grad():
        for i in range(0, num_voxels, chunk_size):
            end = min(i + chunk_size, num_voxels)
            b_coords = coords_voxel_flat[i:end]
            b_knn = knn_cache_flat[i:end]
            b_targets = img_flat[i:end]

            with torch.amp.autocast('cuda', enabled=cfg.amp):
                pred = gs(b_coords, b_knn)
                mse_sum += F.mse_loss(pred, b_targets, reduction='sum').item()
    gs.train()

    full_mse = mse_sum / num_voxels
    final_psnr = 10 * math.log10((max_img_val ** 2) / full_mse) if full_mse > 0 else 100.0

    print(f"--> Final Full Volume PSNR: {final_psnr:.2f} dB")
    history['outside'] = outside()                                                                      # ADDED
    print(f"--> Gaussians beyond the region margin ({margin:.1f} mm): {history['outside']} of {cfg.num_gaussians}")
    with torch.no_grad():                                                                               # ADDED
        dist = region_dist(field_mus)
    history['dist_p95'], history['dist_max'] = float(dist.quantile(0.95)), float(dist.max())
    history['outside_far'] = int((dist > 3 * margin).sum())
    print(f"--> Region distance of the means (mm): p95 {history['dist_p95']:.1f}, max {history['dist_max']:.1f}; "
          f"beyond 3 x margin: {history['outside_far']}")
    with torch.no_grad():                                                                               # ADDED
        ratio = log_aniso(gs_raw, exact=True).exp()
        P = gs_raw.get_precision_matrices().float()
        sig = torch.linalg.eigvalsh(P).clamp_min(1e-12).rsqrt()                                         # (N, 3) mm
    history['aniso_median'], history['aniso_p95'] = float(ratio.median()), float(ratio.quantile(0.95))
    print(f"--> Gaussian shape: sigma_max / sigma_min median {history['aniso_median']:.2f}, p95 "
          f"{history['aniso_p95']:.2f}; sigma (mm) median min / mid / max axis "
          f"{float(sig[:, 2].median()):.2f} / {float(sig[:, 1].median()):.2f} / {float(sig[:, 0].median()):.2f}")

    # Guarantee final images are saved if log_images is True
    if log_images:
        final_step_dir = subject_out_dir / str(cfg.max_epochs)
        final_step_dir.mkdir(parents=True, exist_ok=True)
        save_visualization(gs, img_tensor, knn_index, cfg.max_epochs, final_step_dir, device)

    history['loss'] = loss_hist.tolist()                                                                 # ADDED
    no_compile.__exit__(None, None, None)                                                               # ADDED
    return dict(gs=gs, gs_raw=gs_raw, coords=coords_voxel_flat, knn_cache=knn_cache_flat,               # CHANGED
                knn_index=knn_index, final_psnr=final_psnr, fit_seconds=fit_seconds, history=history, cfg=cfg)
