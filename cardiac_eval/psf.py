"""
Point-spread function (PSF) of acquired pixels: the slice-profile convention of every method (thicknesses, in-plane
FWHM, sigma_mm) and the Monte Carlo forward model of the INR baselines (--psf-samples); an analytic renderer (gaussgen's
Gaussians) uses the same profile.

An acquired pixel does not sample the continuous intensity f at its centre p: it integrates f over the slice profile,

    I(p) = integral PSF(u) f(p + u) du,

which matters most through-plane (thick slices). As in INR slice-to-volume reconstruction (NeSVoR, Xu et al., IEEE TMI
2023; the Gaussian PSF of SVR, Kuklisova-Murgasova et al., MedIA 2012), the integral is approximated by Monte Carlo:

    I(p) ~ 1/K sum_k f(p + u_k),   u_k ~ PSF,

with K = --psf-samples offsets drawn per pixel, fresh at every training step (an unbiased estimate of the blurred
prediction), and the loss compares the averaged prediction with the acquired value.

The PSF is a 3D Gaussian in the frame of the pixel's own slice -- its two in-plane pixel axes and its normal -- so each
plane is blurred along its own orientation: FWHM = --psf-inplane-fwhm pixels (of that slice's spacing) in-plane and the
slice thickness along the normal. UK Biobank protocol (Petersen et al., JCMR 2016): SAX cines 8 mm slices
(--psf-thickness-mm; 10 mm spacing), long-axis cines 6 mm (--psf-la-thickness-mm; the files' 7.5 mm header spacing is
not the thickness). The in-plane default (one pixel) and the SAX thickness are those of the Gaussian-splatting forward
model of this repository (gaussgen/gaussian_splatting/model/psf.py), so the INR baselines and the Gaussian model see
the data through the same PSF (SVR papers often use 1.2 pixels in-plane). The cardiac phase is not blurred.
The slice-thickness forward model is always on by default; --psf off (or --psf-samples 0) turns it off -- point
samples at the pixel centres -- for debugging and ablations only.

Training uses SAX slices only. Rendering for evaluation (cardiac_eval.planes; the INR renderer
implicit_baselines/shared/render.py) applies the forward model of the plane being
rendered -- SAX slices and the planes between them with the SAX profile, long-axis planes with the LA profile -- with
offsets from a fixed seed, so predictions are compared with acquired images as the scanner would have recorded them.
"""
import math
from dataclasses import asdict, dataclass

import torch

FWHM = 2.0 * math.sqrt(2.0 * math.log(2.0))          # FWHM / sigma of a Gaussian


@dataclass
class PSF:
    samples: int = 16                     # Monte Carlo samples per pixel (0: off, point samples at pixel centres)
    inplane_fwhm_px: float = 1.0          # in-plane FWHM, in pixels of the slice
    thickness_mm: float = 8.0             # through-plane FWHM of SAX slices (and the planes between them)
    la_thickness_mm: float = 6.0          # through-plane FWHM of long-axis slices

    @property
    def k(self) -> int:
        """Network points per pixel: the sample count, 1 without the PSF."""
        return max(1, int(self.samples))

    @property
    def enabled(self) -> bool:
        return self.samples > 0

    def thickness_for(self, kind: str) -> float:
        """Slice thickness of a plane kind ('sax', 'interp', 'la')."""
        return self.la_thickness_mm if kind == "la" else self.thickness_mm

    def sigma_mm(self, spacing_mm: torch.Tensor, thickness_mm: float | None = None) -> torch.Tensor:
        """Standard deviations (..., 3) along (pixel axis i, pixel axis j, slice normal) for pixel spacings (..., 2) and
        a slice thickness (default the SAX one)."""
        s = torch.empty(*spacing_mm.shape[:-1], 3, dtype=torch.float32, device=spacing_mm.device)
        s[..., :2] = spacing_mm * self.inplane_fwhm_px
        s[..., 2] = self.thickness_mm if thickness_mm is None else thickness_mm
        return s / FWHM

    def covariance_mm(self, axes: torch.Tensor, spacing_mm: torch.Tensor, kind: str = "sax") -> torch.Tensor:
        """The slice profile of a plane as a (3, 3) covariance in world mm, for analytic renderers (gaussgen's
        Gaussians: a primitive (mu, Sigma) seen through the PSF is the Gaussian (mu, Sigma + C) with amplitude
        sqrt(det Sigma / det(Sigma + C))): FWHM inplane_fwhm_px pixels along the plane's pixel axes and the kind's
        slice thickness (thickness_for) along its normal -- the same profile the Monte Carlo samples (samples) draw
        from. axes: (3, 3) rows = unit pixel axes i, j and the normal (cardiac_eval.sax planes' 'axes', or
        sax.geometry(affine)); spacing_mm: (2,) in-plane pixel spacing. The sample count plays no role here."""
        axes = torch.as_tensor(axes, dtype=torch.float32)
        sig = self.sigma_mm(torch.as_tensor(spacing_mm, dtype=torch.float32, device=axes.device),
                            self.thickness_for(kind))
        return axes.T @ torch.diag(sig ** 2) @ axes

    def describe(self) -> str:
        if not self.enabled:
            return "PSF off (pixel-centre samples)"
        return (f"Gaussian PSF, {self.samples} Monte Carlo samples per pixel (FWHM {self.inplane_fwhm_px:g} px in-plane, "
                f"{self.thickness_mm:g} mm through SAX slices, {self.la_thickness_mm:g} mm through LA slices)")


def add_psf_args(ap, inherit: bool = False) -> None:
    """--psf-samples, --psf-inplane-fwhm, --psf-thickness-mm, --psf-la-thickness-mm (inherit: default None = the
    training run's)."""
    from .cli import str2bool
    c = PSF()
    g = ap.add_argument_group("point-spread function (Monte Carlo forward model)")
    dflt = (lambda v: None) if inherit else (lambda v: v)
    tail = "Default: the training run's" if inherit else "Default: %(default)s"
    g.add_argument("--psf", type=str2bool, default=dflt(True), metavar="BOOL",
                   help="The slice-thickness forward model (on by default; off only for debugging / ablations: point "
                        f"samples at the pixel centres, as --psf-samples 0). {tail}")
    g.add_argument("--psf-samples", type=int, default=dflt(c.samples),
                   help=f"Monte Carlo samples of the PSF per acquired pixel; each step evaluates the network at "
                        f"pixels x samples points (0: no PSF, the pixel centres). {tail}")
    g.add_argument("--psf-inplane-fwhm", type=float, default=dflt(c.inplane_fwhm_px),
                   help=f"In-plane FWHM of the Gaussian PSF in pixels of the slice. {tail}")
    g.add_argument("--psf-thickness-mm", type=float, default=dflt(c.thickness_mm),
                   help=f"Through-plane FWHM of SAX slices (slice thickness) in mm. {tail}")
    g.add_argument("--psf-la-thickness-mm", type=float, default=dflt(c.la_thickness_mm),
                   help=f"Through-plane FWHM of long-axis slices in mm (evaluation along LA planes). {tail}")


def from_args(args, stored: dict | None = None) -> PSF:
    """The PSF of the arguments; options left at None take the stored (training run's) values."""
    base = PSF(**stored) if stored else PSF()
    pick = lambda v, d: d if v is None else v                                           # noqa: E731
    samples = 0 if getattr(args, "psf", None) is False else pick(args.psf_samples, base.samples)
    return PSF(samples=samples,
               inplane_fwhm_px=pick(args.psf_inplane_fwhm, base.inplane_fwhm_px),
               thickness_mm=pick(args.psf_thickness_mm, base.thickness_mm),
               la_thickness_mm=pick(args.psf_la_thickness_mm, base.la_thickness_mm))


def to_dict(psf: PSF) -> dict:
    return asdict(psf)


def observe(pred: torch.Tensor, k: int) -> torch.Tensor:
    """The predicted acquired values: (..., P * k) network outputs (k Monte Carlo samples per pixel, samples fastest)
    -> (..., P) means. k = 1: unchanged."""
    return pred if k <= 1 else pred.unflatten(-1, (-1, k)).mean(-1)
