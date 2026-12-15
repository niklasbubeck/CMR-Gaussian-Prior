"""
Rendering of planes (acquired SAX slices, the planes halfway between them and the long-axis views; shared/sax.py) for
evaluation, videos and saved predictions, the same for every pipeline: the pipeline supplies only
predict(x (N, 4)) -> (N,), its network at one subject's code / weights.

A plane is rendered into a black (F, X, Y) image: only the pixels of its sampling region are evaluated, through the
forward model of that plane -- each pixel's world position (the plane's own affine) plus the PSF's K Monte Carlo
offsets along the plane's own pixel axes and normal, with its slice thickness (SAX 8 mm, long-axis 6 mm; shared/psf.py;
renderer(), the evaluation: K = EVAL_PSF_SAMPLES = 128 whatever the training's --psf-samples, since 2026-11-19 -- the
Monte Carlo error of 16 offsets per pixel showed as speckle), one set of offsets per pixel shared by all frames and
drawn from a seed fixed per plane, so repeated evaluations differ only by the model -- normalised, the K predictions
averaged, and written back at their pixel indices. Outside the region the image stays 0, and the metrics only count
region pixels.
"""
from dataclasses import replace

import torch

from . import runtime
from .coords import CoordNorm
from cardiac_eval.planes import _plane_seed, plane_points  # noqa: F401
from cardiac_eval.psf import PSF

EVAL_PSF_SAMPLES = 128          # PSF Monte Carlo samples per pixel of the evaluation renderings (training: --psf-samples)


@torch.no_grad()
def render_plane(predict, sax, plane: dict, frames, *, psf: PSF, norm: CoordNorm, device, amp_dtype,
                 chunk: int = 2 ** 20, seed: int = 0) -> torch.Tensor:
    """Plane `plane` of sax at its loaded frames `frames` (local indices) -> (F', X, Y) float32 in [0, 1] on device, 0
    outside the plane's sampling region. predict: (N, 4) normalised coordinates -> (N,) intensities."""
    device = torch.device(device)
    frames = list(frames)
    mask = plane["mask"]
    out = torch.zeros(len(frames), plane["X"], plane["Y"], device=device)
    ij = mask.nonzero()
    N = len(ij)
    if N == 0 or not frames:
        return out
    g = torch.Generator(device=mask.device)
    g.manual_seed(_plane_seed(seed, plane))
    pts = plane_points(plane, ij, psf, g).to(device)                         # (N, K, 3)
    K = pts.shape[1]
    t = torch.tensor(frames, dtype=torch.float32, device=device) * plane["frame_step"]
    ii, jj = ij[:, 0].to(device), ij[:, 1].to(device)
    per_frame = max(1, chunk // (N * K))
    with runtime.autocast(device, amp_dtype):
        for a in range(0, len(frames), per_frame):
            tt = t[a:a + per_frame]
            x = norm(pts.expand(len(tt), N, K, 3), tt[:, None, None].expand(len(tt), N, K)).reshape(-1, 4)
            pred = torch.cat([predict(x[b:b + chunk]).float().reshape(-1) for b in range(0, len(x), chunk)])
            out[a:a + len(tt), ii, jj] = pred.view(len(tt), N, K).mean(-1)
    return out.clamp_(0, 1)


def renderer(predict_for, sax, *, psf: PSF, norm: CoordNorm, device, amp_dtype, chunk: int = 2 ** 20,
             seed: int = 0):
    """The render callback of the evaluation code: render(plane, frames) -> (F', X, Y), with predict_for(si) the
    pipeline's predict function of subject si (SaxSet index). It honours a plane's slice-profile override
    (cardiac_eval.planes.slice_profile, through plane_points: no PSF, or the SAX profile on a long-axis view), so the
    long-axis montages (cardiac_eval.volume) show those renderings too. Always EVAL_PSF_SAMPLES PSF samples per pixel
    (eval_psf), whatever psf.samples the training used."""
    psf = eval_psf(psf)

    def render(plane, frames):
        return render_plane(predict_for(plane["si"]), sax, plane, frames, psf=psf, norm=norm, device=device,
                            amp_dtype=amp_dtype, chunk=chunk, seed=seed)
    render.supports_profiles = True
    return render


def eval_psf(psf: PSF | None) -> PSF | None:
    """The evaluation's PSF: the training's profile with EVAL_PSF_SAMPLES samples per pixel (off stays off)."""
    return replace(psf, samples=EVAL_PSF_SAMPLES) if psf is not None and psf.enabled else psf
