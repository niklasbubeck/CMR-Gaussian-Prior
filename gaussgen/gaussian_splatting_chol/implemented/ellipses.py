"""
Where the Gaussians are and how wide: each Gaussian's footprint on an evaluation plane, drawn as an ellipse over the
rendering of that plane -- for the acquired SAX slices, the planes halfway between them and the long-axis views
(cardiac_eval.sax planes), next to the montages of cardiac_eval.volume.

The footprint is exact, not a sketch: on a plane x = o + B w (w: pixel coordinates, B: the plane's two pixel axes in
world mm) a 3D Gaussian (mu, P) -- seen through the plane's own slice profile, i.e. (mu, (P^-1 + C)^-1) with amplitude
sqrt(det Sigma / det(Sigma + C)), exactly what render.py evaluates -- contributes the 2D Gaussian

    weight(w) = peak * exp(-1/2 (w - w0)^T A (w - w0)),      A = B^T P B,   w0 = -A^-1 B^T P (o - mu),
    peak = amplitude * exp(-1/2 m),   m = the squared Mahalanobis distance of the plane from mu

(for the additive mode times the Gaussian's intensity: its peak contribution to the image; for the partition of unity
the weight before normalisation). Drawn: the centre w0 and the `n_sigma` contour of that 2D Gaussian (default 1: the
semi-axes are its standard deviations), in a random colour per Gaussian (fixed by its index), the line
opacity proportional to the peak relative to the plane's strongest Gaussian; Gaussians below `min_rel` of it (too far
from the plane to matter) or centred outside the image are left out. With the PSF off the ellipse is the plain cut of
the Gaussian's own ellipsoid through the plane. A long-axis view cuts the SAX stack along its slice normal, so there
the ellipses show the Gaussians' through-plane extent.
"""
from __future__ import annotations

import colorsys
import functools
import math
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from cardiac_eval import images as ce_images
from cardiac_eval.psf import PSF

SUPERSAMPLE = 2                                           # the overlay is drawn at this factor (anti-aliasing)


@functools.lru_cache(maxsize=8)
def colours(n: int, seed: int = 0) -> list[tuple[int, int, int]]:
    """One random colour per Gaussian index (bright, saturated: random hue), fixed by the seed -- a Gaussian has the
    same colour on every plane and in every figure of a run."""
    rng = random.Random(seed)
    return [tuple(int(round(255 * c)) for c in colorsys.hsv_to_rgb(rng.random(), rng.uniform(0.75, 1.0), 1.0))
            for _ in range(n)]


@torch.no_grad()
def footprints(field, plane: dict, psf: PSF | None) -> dict:
    """Every Gaussian of `field` (mus, get_precision_matrices() or precisions, intensities, additive) on `plane`:
    centre (N, 2) in pixel coordinates, A (N, 2, 2) in px^-2 and peak (N,) (module docstring), on the CPU."""
    mu = field.mus.detach().float()
    P = (field.get_precision_matrices() if hasattr(field, "get_precision_matrices") else field.precisions)
    P = P.detach().float()
    A34 = plane["A"].to(mu)
    amp = torch.ones(len(mu), device=mu.device)
    if psf is not None:
        C = psf.covariance_mm(plane["axes"].to(mu), plane["spacing"].to(mu), plane["kind"]).to(mu)
        S2 = torch.linalg.inv(P) + C
        amp = torch.sqrt(torch.linalg.det(S2).reciprocal() / torch.linalg.det(P)).clamp_min(0)
        P = torch.linalg.inv(S2)
    B = A34[:, :2]                                                              # (3, 2) world mm per pixel
    d0 = (A34[:, 2] * float(plane["k"]) + A34[:, 3]) - mu                       # plane origin - centre (N, 3)
    g = torch.einsum("ia,nij,nj->na", B, P, d0)
    A2 = torch.einsum("ia,nij,jb->nab", B, P, B)
    w0 = -torch.linalg.solve(A2, g[..., None])[..., 0]
    m = (torch.einsum("ni,nij,nj->n", d0, P, d0) + (g * w0).sum(-1)).clamp_min(0)
    peak = amp * torch.exp(-0.5 * m)
    if getattr(field, "additive", False):
        peak = peak * field.intensities.detach().float().mean(-1)
    return dict(centre=w0.cpu(), A=A2.cpu(), peak=peak.cpu())


def overlay(image: torch.Tensor, fp: dict, factor: int, n_sigma: float = 1.0, min_rel: float = 0.05) -> tuple:
    """image (X, Y) in [0, 1] enlarged by `factor` (nearest, first axis horizontal as in the montages) with the
    footprints fp drawn on it -> ((Y * factor, X * factor, 3) uint8, number of Gaussians drawn)."""
    X, Y = image.shape
    g = (image.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy().T          # (Y, X): x horizontal
    base = Image.fromarray(g).resize((X * factor, Y * factor), Image.NEAREST).convert("RGBA")
    s = factor * SUPERSAMPLE
    layer = Image.new("RGBA", (X * s, Y * s), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    c, A, peak = fp["centre"], fp["A"], fp["peak"]
    top = float(peak.max()) if len(peak) else 0.0
    inside = (c[:, 0] > -0.5) & (c[:, 0] < X - 0.5) & (c[:, 1] > -0.5) & (c[:, 1] < Y - 0.5)
    keep = (inside & (peak >= min_rel * top)).nonzero()[:, 0] if top > 0 else []
    t = torch.linspace(0, 2 * math.pi, 49)
    circle = torch.stack([t.cos(), t.sin()], -1) * n_sigma                         # (49, 2)
    rgb = colours(len(peak))                                                       # by Gaussian index
    for i in sorted((int(i) for i in keep), key=lambda i: float(peak[i])):         # the strongest on top
        lam, V = torch.linalg.eigh(A[i].double())                                  # A = V diag(lam) V^T (robust to
        if not torch.isfinite(lam).all():                                          # near-singular footprints)
            continue
        offs = (V * lam.clamp_min(1e-12).rsqrt()) @ circle.T.double()              # w = w0 + V lam^-1/2 u
        pts = (c[i] + offs.T.float() + 0.5) * s                                    # the n_sigma contour
        a = int(round(255 * (0.25 + 0.75 * float(peak[i]) / top)))
        draw.line([tuple(p) for p in pts.tolist()], fill=(*rgb[i], a), width=SUPERSAMPLE)
        x, y = ((c[i] + 0.5) * s).tolist()
        r = 0.75 * SUPERSAMPLE
        draw.ellipse([x - r, y - r, x + r, y + r], fill=(*rgb[i], a))
    layer = layer.resize((X * factor, Y * factor), Image.LANCZOS)
    return np.asarray(Image.alpha_composite(base, layer).convert("RGB")), len(keep)


def _grid(tiles: list[tuple[str, np.ndarray, str, np.ndarray]], header: list[str]) -> np.ndarray:
    """tiles: (label, plain image, label, overlay image), both (h, w, 3) uint8, side by side under their labels, in a
    roughly landscape grid under the header lines -> (H, W, 3) uint8."""
    gap, tile_gap, LH, LINE = 6, 24, ce_images.LABEL_H, ce_images.LINE_H
    tw = max(a.shape[1] + gap + b.shape[1] for _, a, _, b in tiles)
    th = max(max(a.shape[0], b.shape[0]) for _, a, _, b in tiles) + LH
    n = len(tiles)
    cols = max(1, min(n, round(math.sqrt(1.5 * n * th / tw))))
    rows = math.ceil(n / cols)
    W = max(cols * tw + (cols - 1) * tile_gap, 480)
    font, hfont = ce_images._font(ce_images.FONT_PX), ce_images._font(ce_images.HEADER_PX)
    probe = ImageDraw.Draw(Image.new("L", (W, LINE)))
    lines = [ln for p in header for ln in ce_images._wrap(probe, p, W - 8, hfont)]
    head = 8 + LINE * len(lines)
    canvas = Image.new("RGB", (W, head + rows * th + (rows - 1) * tile_gap), (0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    for i, ln in enumerate(lines):
        draw.text((4, 4 + LINE * i), ln, fill=(255, 255, 255), font=hfont)
    for k, (la, a, lb, b) in enumerate(tiles):
        r, c = divmod(k, cols)
        x, y = c * (tw + tile_gap), head + r * (th + tile_gap)
        for lab, im in ((la, a), (lb, b)):
            canvas.paste(Image.fromarray(im), (x, y + LH))
            draw.text((x + 2, y + 2), ce_images._fit(draw, lab, im.shape[1] - 4, font), fill=(255, 255, 255), font=font)
            x += im.shape[1] + gap
    return np.asarray(canvas)


@torch.no_grad()
def save_ellipses(sax, si: int, field, render, psf: PSF | None, stem: Path, title: str = "", scale: float = 1.0,
                  n_sigma: float = 1.0, min_rel: float = 0.05, display_px: int = 560) -> dict:
    """The ellipse figures of subject si of sax for a fitted field (or GaussianSet) and its render callback
    (render.renderer): <stem>_ellipses.png (SAX slices), <stem>_interp_ellipses.png (planes halfway between adjacent
    slices) and <stem>_la_ellipses.png (long-axis views) -- per plane the rendering | the rendering with the Gaussians'
    footprints. Frame 0 (the fit is static). -> {"still": path, "still_interp": path, "still_la": path} (those
    written)."""
    stem, title = Path(stem), title or Path(stem).name
    groups = [("", "SAX slices", sax.planes(si), lambda p: f"s{p['index']}"),
              ("_interp", "planes halfway between SAX slices",
               sax.intermediate_planes(si) if sax.n_slices(si) > 1 else [], lambda p: f"s{p['k']:g}"),
              ("_la", "long-axis views (never fitted)", sax.la_planes(si), lambda p: p["view"])]
    seen = "through the plane's slice profile (PSF)" if psf is not None else "the cut of its ellipsoid, no PSF"
    out = {}
    for suffix, what, planes, name in groups:
        if not planes:
            continue
        factor = max(1, round(scale * math.ceil(display_px / max(max(p["X"], p["Y"]) for p in planes))))
        tiles, total = [], 0
        for p in planes:
            img = render(p, [0])[0].float().cpu()                                  # (X, Y), black outside the region
            plain = np.repeat((img.clamp(0, 1) * 255).round().to(torch.uint8).numpy().T[..., None], 3, -1)
            plain = np.asarray(Image.fromarray(plain).resize((p["X"] * factor, p["Y"] * factor), Image.NEAREST))
            over, n = overlay(img, footprints(field, p, psf), factor, n_sigma, min_rel)
            total += n
            tiles.append((f"GS {name(p)}", plain, f"GS {name(p)}: {n} Gaussians", over))
        header = [f"{title}: {what} -- Gaussian footprints",
                  f"per tile: GS = prediction | the same with each Gaussian's footprint on this plane ({seen}): centre "
                  f"and {n_sigma:g} sigma ellipse (semi-axes = {n_sigma:g} standard deviation), one random colour per "
                  f"Gaussian (the same on every plane), opacity = its peak weight relative to the plane's strongest; shown "
                  f"from {100 * min_rel:g} % ({total} footprints of {len(field.mus)} Gaussians over {len(planes)} "
                  f"planes)"]
        path = stem.with_name(f"{stem.name}{suffix}_ellipses.png")
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(_grid(tiles, header)).save(path)
        out["still" + suffix] = path
    return out
