"""
The render callback of the shared evaluation (cardiac_eval.evaluation.Evaluator, cardiac_eval.volume) for a fitted
Gaussian field: render(plane, frames) -> (len(frames), X, Y) in [0, 1].

Per plane (an acquired SAX slice, a plane halfway between two slices, a long-axis view; cardiac_eval.sax), seen
through that plane's own slice profile -- the analytic PSF of the repository's convention
(cardiac_eval.psf.PSF.covariance_mm: one pixel in-plane, the SAX thickness for SAX and in-between planes, the LA
thickness for long-axis views, along the plane's own normal) -- or point samples with the PSF off; partition of unity
or plain sum as the field was fitted. Black outside the plane's sampling region. A fit of one frame (ED) is static:
every requested frame shows the same image. Each plane is rendered once per callback (cached). Two methods:

  splat  (default) every Gaussian splatted onto the plane and summed at the pixels of its sampling region
         (plane_splat.py: the forward model of the slice-splatting trainer, train_splat.py, the same code): no
         truncation. The PSF in float64 by psf_observed (field.py), as in training.
  knn    LEGACY: each pixel centre from its exact k nearest Gaussians by centre distance (torch.cdist), default
         k = LEGACY_K. Truncating the sum under-reports dense / additive fits: 4096 additive Gaussians lost ~6 dB
         of PSNR at the former k = 256 (2026-11-15). Kept for comparisons with older results.

GaussianSet wraps Gaussians that are not a fitted field -- a dataset target, a sample of the generative prior -- so
renderer() takes them too.
"""
from __future__ import annotations

import torch

from cardiac_eval.planes import plane_points, profile_tag, slice_profile
from cardiac_eval.psf import PSF

from .plane_splat import footprint_sum, plane_footprints

METHODS = ("splat", "knn")
LEGACY_K = 2048                     # the knn method's neighbours (formerly 32 / SplatConfig.K = 256)


def psf_of(cfg) -> PSF | None:
    """The slice profile of a fit's configuration -- a TrainConfig, or the train_config dict a dataset's config.json
    stores (datasets built before the PSF fields existed used their defaults) -- or None with the PSF off."""
    get = cfg.get if isinstance(cfg, dict) else lambda k, d=None: getattr(cfg, k, d)
    if not get("use_psf", True):
        return None
    return PSF(inplane_fwhm_px=get("psf_inplane_fwhm_px", 1.0), thickness_mm=get("psf_thickness_mm", 8.0),
               la_thickness_mm=get("psf_la_thickness_mm", 6.0))


def _auto_chunk(per_item: int, budget: int = 2 ** 24) -> int:
    """Points per chunk so that a (chunk, per_item) array stays near `budget` elements."""
    return max(256, budget // max(1, int(per_item)))


# ------------------------------------------------------------------------------------------------------- splat --
def mixture(field) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    """(means (G, 3) float64 world mm, lower Cholesky factors of the precisions (G, 3, 3) float64, intensities
    (G, C) float32, additive) of a fitted SAXGaussianIntensityField or a GaussianSet."""
    with torch.no_grad():
        L = field.get_L_matrix() if hasattr(field, "get_L_matrix") else field.L
        f = field.intensities.detach().float()
        return (field.mus.detach().double(), L.detach().double(), f[:, None] if f.ndim == 1 else f,
                bool(field.additive))


@torch.no_grad()
def splat_pixels(mus: torch.Tensor, L: torch.Tensor, intensities: torch.Tensor, pix: torch.Tensor, B: torch.Tensor,
                 origin: torch.Tensor, psf_cov: torch.Tensor | None = None, additive: bool = False,
                 chunk: int | None = None) -> torch.Tensor:
    """The mixture -- means mus (G, 3) world mm, precisions L L^T (L (G, 3, 3) lower Cholesky), intensities (G, C) --
    at pixels pix (M, 2) (pixel coordinates) of the plane x = origin + B w (origin (3,), B (3, 2) world mm per pixel),
    every Gaussian splatted (plane_splat.py), seen through psf_cov (the plane's slice profile, (3, 3) world mm;
    None: point samples): (M, C). The per-Gaussian quantities (PSF, footprints) in float64, the dense pixel x
    Gaussian sums in float32 as in training."""
    from .field import psf_observed                          # field.py imports this module lazily
    dev = mus.device
    with torch.autocast(dev.type, enabled=False):
        L = L.to(dev, torch.float64)
        if psf_cov is not None:
            P2, amp, _ = psf_observed(L, psf_cov.to(dev, torch.float64))
        else:
            P2, amp = (L[:, :, None, :] * L[:, None, :, :]).sum(-1), None              # L L^T, no matmul
        w0, peak, a, b, d = plane_footprints(P2, mus.to(dev, torch.float64), B.to(dev, torch.float64),
                                             origin.to(dev, torch.float64)[None], amp)
        w0, peak = w0.float(), peak.float()
        a, b, d = a.float()[None], b.float()[None], d.float()[None]
        f = intensities.to(dev, torch.float32)
        m = chunk or _auto_chunk(len(mus))
        pix = pix.to(dev, torch.float32)
        out = torch.empty(len(pix), f.shape[1], device=dev)
        for i in range(0, len(pix), m):
            w = pix[None, i:i + m]
            for ch in range(f.shape[1]):
                out[i:i + m, ch] = footprint_sum(w, w0, peak, a, b, d, f[None, :, ch], additive)[0]
        return out


def psf_covariance64(psf: PSF | None, plane: dict, device) -> torch.Tensor | None:
    """cardiac_eval.psf.PSF.covariance_mm of a plane's slice profile (cardiac_eval.planes.slice_profile: its own,
    or plane['profile']) -- axes^T diag(sigma^2) axes -- in float64 (the float32 matmul there runs as TF32 under the
    original fitting code's matmul precision); None without a PSF or for point samples (profile 'none')."""
    prof = slice_profile(plane) if psf is not None else None
    if prof is None:
        return None
    axes, spacing, kind = prof
    axes = axes.to(device, torch.float64)
    sig = psf.sigma_mm(spacing.to(device, torch.float32), psf.thickness_for(kind)).double()
    return (axes.T * sig ** 2) @ axes


# --------------------------------------------------------------------------------------------- knn (legacy) --
@torch.no_grad()
def render_points(mus: torch.Tensor, precisions: torch.Tensor, intensities: torch.Tensor, points: torch.Tensor,
                  psf_cov: torch.Tensor | None = None, k: int = LEGACY_K, additive: bool = False,
                  chunk: int | None = None) -> torch.Tensor:
    """LEGACY (the knn method; splat_pixels is the default). Gaussians -- means (K, 3) in world mm, precisions
    (K, 3, 3) in mm^-2, intensities (K, C) -- at world points (M, 3) mm -> (M, C): each point from its exact k nearest
    Gaussians (torch.cdist), seen through psf_cov -- a plane's slice profile as a (3, 3) world-mm covariance
    (cardiac_eval.psf.PSF.covariance_mm): covariance Sigma + C, amplitude sqrt(det Sigma / det(Sigma + C)); None:
    point samples -- as a partition of unity (the normalised mixture) or, additive, the plain sum. fp32. chunk:
    points per chunk (default: by k)."""
    with torch.autocast(points.device.type, enabled=False):
        P, mu, f = precisions.float(), mus.float(), intensities.float()
        amp = None
        if psf_cov is not None:
            S2 = torch.linalg.inv(P) + psf_cov.to(P)
            amp = torch.sqrt(torch.linalg.det(S2).reciprocal() / torch.linalg.det(P)).clamp_min(0)
            P = torch.linalg.inv(S2)
        k = min(int(k), len(mu))
        chunk = chunk or _auto_chunk(16 * k, 2 ** 26)
        out = []
        for i in range(0, len(points), chunk):
            x = points[i:i + chunk].float()
            idx = torch.cdist(x, mu).topk(k, largest=False).indices
            d = x[:, None] - mu[idx]
            w = torch.exp(-0.5 * torch.einsum('mki,mkij,mkj->mk', d, P[idx], d))
            if amp is not None:
                w = w * amp[idx]
            if not additive:
                w = w / (w.sum(-1, keepdim=True) + 1e-6)
            out.append(torch.einsum('mk,mkc->mc', w, f[idx]))
        return torch.cat(out) if out else torch.zeros(0, f.shape[1], device=points.device)


# ------------------------------------------------------------------------------------------------ GaussianSet --
class GaussianSet:
    """Gaussians that are not a fitted field (a dataset target, a generated sample) with the field's evaluation
    interface (mus, L, intensities, additive; render_points), for renderer(): means (K, 3) world mm, precisions
    (K, 3, 3) mm^-2 (or their lower Cholesky factors L, from_cholesky), intensities (K,) or (K, C) in [0, 1];
    additive: plain sum instead of the partition of unity."""

    def __init__(self, mus, precisions, intensities, additive: bool = False, device=None, L=None):
        dev = torch.device(device) if device is not None else (mus.device if torch.is_tensor(mus) else "cpu")
        self.mus = torch.as_tensor(mus, dtype=torch.float32, device=dev)
        self.precisions = torch.as_tensor(precisions, dtype=torch.float32, device=dev)
        if L is None:
            L, info = torch.linalg.cholesky_ex(torch.as_tensor(precisions, device=dev).double())
            if bool((info != 0).any()):
                raise ValueError("GaussianSet: precisions not positive definite")
        self.L = torch.as_tensor(L, device=dev).double()             # float64: splat's PSF (psf_observed)
        f = torch.as_tensor(intensities, dtype=torch.float32, device=dev)
        self.intensities = f[:, None] if f.ndim == 1 else f
        self.additive = bool(additive)

    @classmethod
    def from_cholesky(cls, mus, L, intensities, additive: bool = False, device=None) -> "GaussianSet":
        """From the lower-triangular Cholesky factors L (K, 3, 3) of the precisions (P = L L^T)."""
        L = torch.as_tensor(L, device=device).double()
        P = (L[:, :, None, :] * L[:, None, :, :]).sum(-1)               # L L^T in float64, no TF32 matmul
        return cls(mus, P.float(), intensities, additive, device, L=L)

    def render_points(self, points: torch.Tensor, psf_cov: torch.Tensor | None = None, k: int = LEGACY_K,
                      chunk: int | None = None) -> torch.Tensor:
        """LEGACY (knn): see render_points."""
        return render_points(self.mus, self.precisions, self.intensities, points.to(self.mus.device), psf_cov, k,
                             self.additive, chunk)


# --------------------------------------------------------------------------------------------------- renderer --
def renderer(field, *, psf: PSF | None, method: str = "splat", k: int = LEGACY_K, chunk: int | None = None):
    """render(plane, frames) of a fitted SAXGaussianIntensityField or a GaussianSet (module docstring); psf:
    psf_of(cfg); method 'splat' (default: every Gaussian splatted onto each plane) or 'knn' (legacy: the k nearest
    Gaussians per pixel). Honours a plane's slice-profile override (cardiac_eval.planes.slice_profile: no PSF, or the
    SAX profile on a long-axis view), so the long-axis montages (cardiac_eval.volume) show those renderings too."""
    if method not in METHODS:
        raise ValueError(f"renderer: method {method!r}, not one of {METHODS}")
    device = field.mus.device
    cache: dict = {}
    mix: list = []                                                  # the mixture, read once per callback

    @torch.no_grad()
    def render(plane: dict, frames) -> torch.Tensor:
        key = (plane["si"], plane["kind"], float(plane["k"]), plane.get("view"), profile_tag(plane))
        if key not in cache:
            mask = plane["mask"].to(device)
            ij = mask.nonzero()
            img = torch.zeros(plane["X"], plane["Y"], device=device)
            cov = psf_covariance64(psf, plane, device)                              # the plane's slice profile
            if method == "splat":
                if not mix:
                    mix.extend(mixture(field))
                mu, L, f, additive = mix
                A = plane["A"].to(device, torch.float64)                            # (3, 4): ijk -> world mm
                origin = A[:, 2] * float(plane["k"]) + A[:, 3]
                vals = splat_pixels(mu, L, f, ij.float(), A[:, :2], origin, cov, additive, chunk)
            else:
                geo = dict(plane, A=plane["A"].to(device), axes=plane["axes"].to(device))
                pts = plane_points(geo, ij)[:, 0]                                   # (N, 3) world mm, pixel centres
                vals = field.render_points(pts, None if cov is None else cov.float(), k, chunk)
            img[ij[:, 0], ij[:, 1]] = vals[:, 0].clamp(0, 1)
            cache[key] = img
        return cache[key][None].expand(len(list(frames)), -1, -1).clone()

    render.supports_profiles = True
    return render
