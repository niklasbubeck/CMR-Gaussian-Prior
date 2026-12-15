"""
Plane geometry shared by every renderer of the evaluation planes (cardiac_eval.sax: acquired SAX slices, the planes
halfway between them, long-axis views): the world position of a plane's pixels, optionally with Monte Carlo offsets of
the slice-profile PSF (cardiac_eval.psf) along the plane's own pixel axes and normal, and the fixed per-plane seed of
those offsets (so repeated evaluations of a plane differ only by the model). A renderer -- the INR baselines' Monte
Carlo one (implicit_baselines/shared/render.py) or an analytic one (gaussgen's Gaussians) -- evaluates its model at
these points and writes the region pixels of a black image.

Slice profile: a plane is seen through its own profile (its pixel axes, spacing and kind's thickness) unless
plane['profile'] says otherwise -- 'none' (point samples at the pixel centres) or dict(axes, spacing, kind), another
plane's profile (the SAX slices' on a long-axis view: what the SAX stack sees there). slice_profile() resolves it;
every renderer that honours it marks its render callback with `supports_profiles = True` (cardiac_eval.volume then
adds those renderings to the long-axis montage).
"""
import torch

from .psf import PSF

_KIND_SEED = {"sax": 0, "interp": 0, "la": 7919}
_VIEW_SEED = {None: 0, "2ch": 1, "3ch": 2, "4ch": 3}


def plane_seed(seed: int, plane: dict) -> int:
    return (int(seed) * 1_000_003 + plane["si"] * 4099 + int(round(2 * plane["k"])) + _KIND_SEED[plane["kind"]]
            + 104729 * _VIEW_SEED.get(plane.get("view"), 0) + 12345) % (2 ** 62)


def slice_profile(plane: dict):
    """The slice profile a renderer applies at `plane`: (axes (3, 3) rows = unit pixel axes i, j and the normal,
    in-plane spacing (2,) mm, kind -- for PSF.thickness_for) -- the plane's own, or plane['profile'] (module
    docstring) -- or None for point samples."""
    p = plane.get("profile")
    if p is None:
        return plane["axes"], plane["spacing"], plane["kind"]
    if p == "none":
        return None
    return p["axes"], p["spacing"], p["kind"]


def profile_tag(plane: dict) -> str:
    """A short name of plane's slice profile ('own', 'none', 'as-sax', ...), e.g. for render caches."""
    p = plane.get("profile")
    return "own" if p is None else "none" if p == "none" else f"as-{p['kind']}"


def plane_points(plane: dict, ij: torch.Tensor, psf: PSF | None = None, gen: torch.Generator | None = None):
    """World mm of pixels ij (N, 2) of a plane: (N, K, 3) -- each pixel centre (the plane's affine at slice index
    plane['k']) plus K Gaussian PSF offsets along the slice profile's pixel axes and normal (slice_profile: the
    plane's own unless plane['profile'] overrides it), or K = 1 without a PSF."""
    A = plane["A"]
    ijk = torch.cat([ij.float(), torch.full((len(ij), 1), float(plane["k"]), device=ij.device)], 1)
    p = ijk @ A[:, :3].T + A[:, 3]
    prof = slice_profile(plane)
    if psf is None or not psf.enabled or prof is None:
        return p[:, None]
    axes, spacing, kind = prof
    sig = psf.sigma_mm(spacing, psf.thickness_for(kind))                                 # (3,)
    d = torch.randn(len(ij), psf.k, 3, generator=gen, device=ij.device) * sig
    return p[:, None] + d @ axes


_plane_seed = plane_seed
