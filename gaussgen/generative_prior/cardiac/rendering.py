"""
Rendering generated primitive sets, for visual evaluation during training.

The scalar metrics (MAE, chamfer) are weak proxies -- they say a set is near the
target without saying whether it *looks* like a heart. These figures close that
gap by pushing generated primitives through the same normalised-mixture
evaluator used to fit them, and slicing the result in the cardiac frame.

This module and `data.py` are the only places allowed to import from
`gaussian_splatting`; the FRG core stays independent of it.

What it produces:

  reconstruction  source volume | target-fit render | generated render | |diff|
                  The target-fit column is the ceiling: it is what the fitted
                  primitives themselves reproduce, so any gap between it and the
                  generated column is the generative model's error, not the
                  representation's.

  timelapse       the Euler trajectory as a video -- short axis, long axis and
                  primitive density, from noise to sample.
"""

from __future__ import annotations

import numpy as np
import torch

from ...gaussian_splatting.model.gaussians3d import quat_to_rotmat
from ...gaussian_splatting.model.render import evaluate_knn
from ...gaussian_splatting.evaluation.figures import canonical_plane

SLICES = {'mu': slice(0, 3), 'log_s': slice(3, 6), 'quat': slice(6, 10),
          'logit_w': slice(10, 11), 'feat': slice(11, 12)}


# --------------------------------------------------------------------------- #
# Primitive set -> renderable state
# --------------------------------------------------------------------------- #

def to_state(params: torch.Tensor, device) -> dict:
    """(N, 12) parameters -> the tensors `evaluate_knn` expects."""
    p = torch.as_tensor(params, dtype=torch.float32, device=device)
    q = p[:, SLICES['quat']]
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    R = quat_to_rotmat(q)
    s = torch.exp(p[:, SLICES['log_s']]).clamp(1e-4, 1.0)
    Sigma = R @ torch.diag_embed(s ** 2) @ R.transpose(-1, -2)
    return {'x': p[:, SLICES['mu']], 'Sigma': Sigma,
            'w': torch.sigmoid(p[:, SLICES['logit_w']]).squeeze(-1),
            'feat': p[:, SLICES['feat']]}


@torch.no_grad()
def _psf_state(params, device, psf_cov=None):
    """to_state, optionally blurred by the SAX slice profile (targets fitted with the PSF forward model)."""
    st = to_state(params, device)
    if psf_cov is not None:
        S2 = st['Sigma'] + torch.as_tensor(psf_cov, dtype=st['Sigma'].dtype, device=st['Sigma'].device)[None]
        st['w'] = st['w'] * torch.sqrt(torch.linalg.det(st['Sigma']) / torch.linalg.det(S2)).clamp_min(1e-12)
        st['Sigma'] = S2
    return st


def render_plane(params, axis: int, offset_mm: float, half_extent_mm: float,
                 n: int, length_scale_mm: float, device, k_neigh: int = 32, psf_cov=None):
    """Mixture intensity on a plane of constant canonical `axis`."""
    st = _psf_state(params, device, psf_cov)
    coords = canonical_plane(axis, offset_mm, half_extent_mm, n, length_scale_mm)
    q = torch.as_tensor(coords.reshape(-1, 3), dtype=torch.float32, device=device)
    out = evaluate_knn(q, st['x'], st['Sigma'], st['w'], st['feat'], k_neigh=k_neigh)
    return out[:, 0].reshape(n, n).cpu().numpy()


@torch.no_grad()
def render_plane_at_coords(params, coords: np.ndarray, device,
                           k_neigh: int = 32, psf_cov=None) -> np.ndarray:
    """Mixture intensity at arbitrary (n, n, 3) canonical query coordinates."""
    st = _psf_state(params, device, psf_cov)
    q = torch.as_tensor(coords.reshape(-1, 3), dtype=torch.float32, device=device)
    out = evaluate_knn(q, st['x'], st['Sigma'], st['w'], st['feat'], k_neigh=k_neigh)
    return out[:, 0].reshape(coords.shape[:2]).cpu().numpy()


def oblique_plane_coords(normal_world: np.ndarray, u_world: np.ndarray,
                         offset_mm: float, half_extent_mm: float, n: int,
                         R: np.ndarray, origin: np.ndarray,
                         length_scale_mm: float) -> np.ndarray:
    """(n, n, 3) canonical coords for a world-anchored oblique plane.

    Point on the plane in world:  origin + offset * n_hat + u * u_hat + v * v_hat
    Canonical (via `world = coord * ls @ R + origin`):
        coord = ((offset * n_hat + u * u_hat + v * v_hat) @ R.T) / ls
    with `v_hat = n_hat x u_hat` completing a right-handed basis.

    This lets figures render *anatomical* short/long-axis planes when the
    frame the primitives were fit in has R = identity -- as it does for the
    LMDB path, where the SAX slice normal comes from `affine[:3, 2]` rather
    than being aligned to cardiac +z.
    """
    n_hat = normal_world / max(np.linalg.norm(normal_world), 1e-9)
    u_hat = u_world - (u_world @ n_hat) * n_hat
    u_hat = u_hat / max(np.linalg.norm(u_hat), 1e-9)
    v_hat = np.cross(n_hat, u_hat)

    g = np.linspace(-half_extent_mm, half_extent_mm, n)
    uu, vv = np.meshgrid(g, g, indexing='ij')                 # (n, n)
    world_off = (uu[..., None] * u_hat + vv[..., None] * v_hat
                 + offset_mm * n_hat)                          # (n, n, 3)
    coord = (world_off @ R.T) / length_scale_mm
    return coord.astype(np.float32)


def sample_volume(volume: np.ndarray, affine: np.ndarray, R: np.ndarray,
                  origin: np.ndarray, coords: np.ndarray,
                  length_scale_mm: float) -> np.ndarray:
    """Interpolate a source volume at canonical cardiac coordinates."""
    from scipy import ndimage
    flat = coords.reshape(-1, 3)
    world = flat * length_scale_mm @ R + origin
    inv = np.linalg.inv(affine)
    vox = world @ inv[:3, :3].T + inv[:3, 3]
    out = ndimage.map_coordinates(volume, vox.T, order=1, mode='constant', cval=-1.0)
    return out.reshape(coords.shape[:2])


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #

def _planes(sa_offsets_mm):
    p = [(2, z, f'SA z={z:+.0f}mm') for z in sa_offsets_mm]
    p.append((1, 0.0, 'LA y=0mm'))
    return p


def _planes_from_affine(geom: dict, sa_offsets_mm):
    """Anatomical planes derived from the SAX affine.

    The SAX slice normal (`affine[:3, 2]`) is the true short-axis normal in
    world; the two in-plane vectors (`affine[:3, 0/1]`) span the SA plane.
    A single long-axis view is spanned by the SAX normal and one in-plane
    direction. When the primitives were fit with R = identity (the LMDB
    path), the cardiac frame equals the world frame, so using world +z as
    the "short-axis" direction produces oblique axial cuts through the
    heart rather than true short-axis views. This helper fixes that by
    building the plane basis from the acquisition geometry.
    """
    aff = np.asarray(geom['affine'], dtype=np.float64)
    R = np.asarray(geom['R'], dtype=np.float64)
    origin = np.asarray(geom['origin'], dtype=np.float64)
    ls = float(geom['length_scale_mm'])

    n_sax = aff[:3, 2] / max(np.linalg.norm(aff[:3, 2]), 1e-9)     # SA normal
    u_sax = aff[:3, 0] / max(np.linalg.norm(aff[:3, 0]), 1e-9)     # SA in-plane
    v_sax = aff[:3, 1] / max(np.linalg.norm(aff[:3, 1]), 1e-9)     # SA in-plane
    return R, origin, ls, [
        # Short-axis stack at three offsets along the acquisition normal.
        *[('SAX z={:+.0f}mm'.format(z), n_sax, u_sax, z) for z in sa_offsets_mm],
        # Long-axis view spanned by the SAX normal and one in-plane axis.
        ('LAX v=0mm', v_sax, u_sax, 0.0),
    ]


def figure_reconstruction(pred, target, subject: str, geom: dict, device,
                          source: np.ndarray | None = None,
                          half_extent_mm: float = 70.0, n: int = 160,
                          sa_offsets_mm=(-20.0, 0.0, 20.0),
                          planes_from_affine: bool | None = None, psf: bool = False):
    """Source | target-fit render | generated render | |difference|.

    `planes_from_affine` controls whether the plane basis is taken from the
    SAX affine (anatomical short/long axis) or from the cardiac axes
    (`+z` long axis, `+x` RV). Default auto-picks: R identity -> affine,
    otherwise cardiac. The auto branch matters because the LMDB targets were
    fit with R = identity, so cardiac-axis planes there give oblique cuts
    labelled "SA".
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    ls = geom['length_scale_mm']
    ext = [-half_extent_mm, half_extent_mm] * 2
    ncol = 4 if source is not None else 3
    pc = None
    if psf:                         # as the metrics: Gaussian slice profile, FWHM 8 mm along the SAX normal, 1 px in-plane
        Aff = np.asarray(geom['affine'], np.float64); z = np.linalg.norm(Aff[:3, :3], axis=0); Q = Aff[:3, :3] / z
        F = 2.0 * np.sqrt(2.0 * np.log(2.0)); D = np.diag([(z[0] / F) ** 2, (z[1] / F) ** 2, (8.0 / F) ** 2])
        Rm = np.asarray(geom.get('R', np.eye(3)), np.float64)
        pc = (Rm @ Q @ D @ Q.T @ Rm.T / ls ** 2).astype(np.float32)
    if planes_from_affine is None:
        planes_from_affine = (
            'R' in geom and np.allclose(np.asarray(geom['R']), np.eye(3), atol=1e-3))
    use_affine = planes_from_affine and 'affine' in geom

    if use_affine:
        R, origin, ls, planes_af = _planes_from_affine(geom, sa_offsets_mm)
        planes = [(title, off) for title, _, _, off in planes_af]
    else:
        planes = [(title, off) for _, off, title in _planes(sa_offsets_mm)]

    fig, axes = plt.subplots(len(planes), ncol, figsize=(3.1 * ncol, 3.2 * len(planes)))
    axes = np.atleast_2d(axes)
    for r, (title, off) in enumerate(planes):
        if use_affine:
            _t, n_hat, u_hat, off = planes_af[r]
            coords = oblique_plane_coords(n_hat, u_hat, off, half_extent_mm, n,
                                          R, origin, ls)
            rt = render_plane_at_coords(target, coords, device, psf_cov=pc)
            rp = render_plane_at_coords(pred, coords, device, psf_cov=pc)
        else:
            axis = _planes(sa_offsets_mm)[r][0]
            coords = canonical_plane(axis, off, half_extent_mm, n, ls)
            rt = render_plane(target, axis, off, half_extent_mm, n, ls, device, psf_cov=pc)
            rp = render_plane(pred, axis, off, half_extent_mm, n, ls, device, psf_cov=pc)
        col = 0
        if source is not None:
            src = sample_volume(source, geom['affine'], geom['R'], geom['origin'],
                                coords, ls)
            axes[r, col].imshow(src.T, origin='lower', extent=ext, cmap='gray',
                                vmin=-1, vmax=1); col += 1
        axes[r, col].imshow(rt.T, origin='lower', extent=ext, cmap='gray',
                            vmin=-1, vmax=1); col += 1
        axes[r, col].imshow(rp.T, origin='lower', extent=ext, cmap='gray',
                            vmin=-1, vmax=1); col += 1
        axes[r, col].imshow(np.abs(rp - rt).T, origin='lower', extent=ext,
                            cmap='inferno', vmin=0, vmax=0.6)
        for c in range(ncol):
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
        axes[r, 0].set_ylabel(title, fontsize=9)

    titles = (['source volume'] if source is not None else []) + \
             ['target fit (ceiling)', 'generated', '|generated - target fit|']
    if psf:
        titles = titles[:-3] + ['target fit (through PSF)', 'generated (through PSF)', '|generated - target fit|']
    for c, t in enumerate(titles):
        axes[0, c].set_title(t, fontsize=10)
    fig.suptitle(f'{subject} — reconstruction from generated primitives', fontsize=12)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #

def subject_geometry(dataset_root, subject_id: str) -> dict:
    """Cardiac frame + affine for one subject, from the built dataset."""
    from pathlib import Path
    npz = np.load(Path(dataset_root) / 'subjects' / f'{subject_id}.npz')
    return {'R': npz['R'].astype(np.float64),
            'origin': npz['origin'].astype(np.float64),
            'affine': npz['affine'].astype(np.float64),
            'length_scale_mm': float(npz['length_scale_mm']),
            'volume_shape': tuple(npz['volume_shape'])}


def load_source_volume(superres_root, subject_id: str,
                       volume_name: str = 'superresolution.nii') -> np.ndarray:
    import nibabel as nib
    from pathlib import Path
    return np.asarray(
        nib.load(Path(superres_root) / subject_id / volume_name).get_fdata(),
        dtype=np.float32)


# --------------------------------------------------------------------------- #
# Sampling timelapse
# --------------------------------------------------------------------------- #

def _to_uint8(a: np.ndarray, lo: float = -1.0, hi: float = 1.0) -> np.ndarray:
    return (np.clip((a - lo) / (hi - lo), 0.0, 1.0) * 255).astype(np.uint8)


@torch.no_grad()
def timelapse_frames(trajectory, geom: dict, device, n: int = 160,
                     half_extent_mm: float = 70.0, k_neigh: int = 32,
                     denormalise=None, density_bins: int = 40) -> np.ndarray:
    """Render an Euler trajectory as a video of the primitives condensing.

    Each frame is three panels:

        short axis (z=0) | long axis (y=0) | primitive density

    The first two come from the same normalised-mixture evaluator used to fit
    the primitives, so a frame is what the current parameter set *renders as*.
    The third splats primitive centres onto the short-axis plane weighted by
    mixture weight, which is what actually shows the set organising -- a render
    can look plausible while the primitives behind it are still disordered.

    Two things the density panel has to get right to be readable at all.
    It is binned coarsely (`density_bins`, then upsampled): 2048 primitives
    spread over n^2 = 25600 bins average 0.08 each, so a fine grid renders as
    static regardless of how ordered the set is. And it is scaled by a single
    maximum taken over the *whole* trajectory, not per frame -- normalising each
    frame independently would divide out precisely the concentration the video
    exists to show.

    Note what is being animated: `trajectory` holds the integration state z,
    which at time t is (1-t)*eps + t*z1. Early frames are therefore genuinely
    noise, not a blurred preview of the answer.

    Args:
        trajectory: list of (B, N, C) CPU tensors from `euler_sample`.
        denormalise: maps normalised parameters back to fitted units. Required,
            because the renderer interprets log-scales and quaternions.

    Returns:
        (T, 3, H, W) uint8, the layout `wandb.Video` expects.
    """
    from scipy import ndimage

    edges = np.linspace(-half_extent_mm, half_extent_mm, density_bins + 1)
    scale = n / density_bins
    renders, densities = [], []

    for z in trajectory:
        p = z[0] if z.dim() == 3 else z
        if denormalise is not None:
            p = denormalise(p)
        ls = geom['length_scale_mm']
        renders.append((
            render_plane(p, 2, 0.0, half_extent_mm, n, ls, device, k_neigh=k_neigh),
            render_plane(p, 1, 0.0, half_extent_mm, n, ls, device, k_neigh=k_neigh)))

        st = to_state(p, device)
        mu_mm = (st['x'][:, :2] * ls).cpu().numpy()
        w = st['w'].cpu().numpy()
        d, _, _ = np.histogram2d(mu_mm[:, 1], mu_mm[:, 0], bins=[edges, edges],
                                 weights=w)
        densities.append(ndimage.zoom(ndimage.gaussian_filter(d, 0.8), scale,
                                      order=1)[:n, :n])

    # One scale for the whole video, so concentration is visible as brightness.
    dmax = max(float(d.max()) for d in densities)
    frames = []
    for (sa, la), d in zip(renders, densities):
        row = np.concatenate([_to_uint8(sa), _to_uint8(la),
                              _to_uint8(d, 0.0, max(dmax, 1e-6))], axis=1)
        frames.append(np.repeat(row[None], 3, axis=0))
    return np.stack(frames).astype(np.uint8)
