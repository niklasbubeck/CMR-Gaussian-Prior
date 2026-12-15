"""
Visual outputs for a fitted primitive set.

Two kinds, because they answer different questions.

**Volumes** (NIfTI, on the source grid) for a proper viewer:
  `recon_intensity`   the rendered reconstruction
  `abs_error`         |reconstruction - target|, i.e. where the fit fails
  `gauss_density`     the *unnormalised* mixture density, sum_k w_k exp(-maha/2).
                      This is the one that shows the Gaussians as such: the
                      rendered intensity is a normalised (partition-of-unity)
                      mixture and therefore looks like anatomy everywhere,
                      including where primitive support is thin. The density
                      field is what reveals coverage, size and anisotropy.
  `primitive_centers` count of primitive centres per voxel -- where capacity went
  `primitive_id`      index of the primitive that dominates each voxel. View
                      with a random lookup table: it shows the tessellation the
                      rendered intensity completely conceals.

**Figures** (PNG) sliced in the *cardiac* frame, not the stored voxel grid.
Planes of constant canonical z are true short-axis views and constant y are
true long-axis views, so the figures double as a check that `fit_cardiac_frame`
got the frame right: if short-axis panels are not roughly circular, it did not.

The primitive figure draws each Gaussian's in-plane 1-sigma marginal as an
ellipse over the anatomy. Marginal, not cross-section -- so an ellipse shows the
primitive's extent in the plane, not its intersection with it.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch
from matplotlib.patches import Ellipse
from scipy import ndimage

from ..model.render import evaluate_knn, knn_indices, scatter_to_volume

PRIMITIVE_COLOUR = '#4c9be8'


# --------------------------------------------------------------------------- #
# Sampling planes in the cardiac frame
# --------------------------------------------------------------------------- #

def canonical_plane(axis: int, offset_mm: float, half_extent_mm: float,
                    n: int, length_scale_mm: float) -> np.ndarray:
    """A square grid on a plane of constant canonical `axis`.

    Returns (n, n, 3) canonical coordinates. The two in-plane axes are the
    remaining two, in increasing index order.
    """
    in_plane = [a for a in range(3) if a != axis]
    g = np.linspace(-half_extent_mm, half_extent_mm, n) / length_scale_mm
    u, v = np.meshgrid(g, g, indexing='ij')
    coords = np.zeros((n, n, 3), dtype=np.float32)
    coords[..., in_plane[0]] = u
    coords[..., in_plane[1]] = v
    coords[..., axis] = offset_mm / length_scale_mm
    return coords


def sample_source(subject, coords: np.ndarray, length_scale_mm: float) -> np.ndarray:
    """Interpolate the source volume at canonical coordinates."""
    flat = coords.reshape(-1, 3)
    world = flat * length_scale_mm @ subject.R + subject.origin
    inv = np.linalg.inv(subject.affine)
    vox = world @ inv[:3, :3].T + inv[:3, 3]
    out = ndimage.map_coordinates(subject.intensity, vox.T, order=1,
                                  mode='constant', cval=-1.0)
    return out.reshape(coords.shape[:2])


@torch.no_grad()
def render_plane(fitter, coords: np.ndarray):
    """Render the primitive set on a canonical plane.

    Returns (intensity, density), each (n, n).
    """
    x, Sigma, w, feat = fitter._canonical_state()
    q = torch.as_tensor(coords.reshape(-1, 3), dtype=x.dtype, device=x.device)
    idx = knn_indices(q, x, fitter.cfg.k_neigh)
    out = evaluate_knn(q, x, Sigma, w, feat, k_neigh=fitter.cfg.k_neigh, idx=idx)
    dens = _density(q, x, Sigma, w, idx)
    shape = coords.shape[:2]
    return (out[:, 0].reshape(shape).cpu().numpy(),
            dens.reshape(shape).cpu().numpy())


@torch.no_grad()
def _density(q, x, Sigma, w, idx, eps: float = 1e-8):
    """Unnormalised mixture density at query points."""
    eye = torch.eye(3, device=x.device, dtype=x.dtype)
    L = torch.linalg.cholesky(Sigma + eps * eye)
    diff = (q[:, None, :] - x[idx])[..., None]
    sol = torch.linalg.solve_triangular(L[idx], diff, upper=False)
    maha = (sol[..., 0] ** 2).sum(-1)
    return (w[idx] * torch.exp(-0.5 * maha)).sum(dim=1)


# --------------------------------------------------------------------------- #
# Volumes
# --------------------------------------------------------------------------- #

@torch.no_grad()
def extra_volumes(fitter, chunk: int = 32768) -> dict[str, np.ndarray]:
    """Reconstruction, error, density and primitive-centre volumes."""
    x, Sigma, w, feat = fitter._canonical_state()
    inten, dens = [], []
    for s in range(0, fitter.coords.shape[0], chunk):
        q = fitter.coords[s:s + chunk]
        idx = knn_indices(q, x, fitter.cfg.k_neigh)
        out = evaluate_knn(q, x, Sigma, w, feat, k_neigh=fitter.cfg.k_neigh, idx=idx)
        inten.append(out[:, 0])
        dens.append(_density(q, x, Sigma, w, idx))
    inten = torch.cat(inten); dens = torch.cat(dens)

    shape = tuple(fitter.subject.intensity.shape)
    err = (inten - fitter.target_i).abs()

    vols = {
        'recon_intensity': scatter_to_volume(inten, fitter.ijk, shape, fill=-1.0),
        'abs_error': scatter_to_volume(err, fitter.ijk, shape),
        'gauss_density': scatter_to_volume(dens, fitter.ijk, shape),
    }
    out = {k: v.cpu().numpy() for k, v in vols.items()}

    # Primitive centres -> voxel histogram.
    world = (x.cpu().numpy() * fitter.cfg.length_scale_mm) @ fitter.subject.R \
        + fitter.subject.origin
    inv = np.linalg.inv(fitter.subject.affine)
    vox = np.rint(world @ inv[:3, :3].T + inv[:3, 3]).astype(int)
    keep = np.all((vox >= 0) & (vox < np.array(shape)), axis=1)
    centres = np.zeros(shape, dtype=np.float32)
    np.add.at(centres, tuple(vox[keep].T), 1.0)
    out['primitive_centers'] = centres

    # Which primitive dominates at each voxel -- view with a random LUT to see
    # the tessellation directly. Rendering hides this completely.
    ids = []
    for s0 in range(0, fitter.coords.shape[0], chunk):
        q = fitter.coords[s0:s0 + chunk]
        idx = knn_indices(q, x, fitter.cfg.k_neigh)
        eye = torch.eye(3, device=x.device, dtype=x.dtype)
        Lc = torch.linalg.cholesky(Sigma + 1e-8 * eye)
        diff = (q[:, None, :] - x[idx])[..., None]
        sol = torch.linalg.solve_triangular(Lc[idx], diff, upper=False)
        gk = w[idx] * torch.exp(-0.5 * (sol[..., 0] ** 2).sum(-1))
        ids.append(idx.gather(1, gk.argmax(dim=1)[:, None])[:, 0])
    ids = torch.cat(ids)
    out['primitive_id'] = scatter_to_volume(
        ids.to(torch.float32), fitter.ijk, shape, fill=-1.0).cpu().numpy().astype(np.int32)

    return out


def save_volumes(fitter, out_dir: Path, tag: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, vol in extra_volumes(fitter).items():
        p = out_dir / f'{tag}_{name}.nii.gz'
        nib.save(nib.Nifti1Image(vol, fitter.subject.affine), p)
        paths.append(p)
    return paths


# --------------------------------------------------------------------------- #
# Ellipses
# --------------------------------------------------------------------------- #

@torch.no_grad()
def plane_ellipses(fitter, axis: int, offset_mm: float, slab_mm: float,
                   max_ellipses: int = 1200):
    """In-plane 1-sigma marginals of the primitives near a plane.

    Returns (centres_mm (N,2), widths, heights, angles_deg, indices), where
    `indices` are the global primitive indices, so callers can colour or
    cross-reference by primitive identity.
    """
    x, Sigma, w, feat = fitter._canonical_state()
    ls = fitter.cfg.length_scale_mm
    x_mm = x.cpu().numpy() * ls
    Sig_mm = Sigma.cpu().numpy() * ls * ls

    sel = np.nonzero(np.abs(x_mm[:, axis] - offset_mm) <= slab_mm / 2.0)[0]
    if len(sel) > max_ellipses:                      # thin out, keep it readable
        sel = np.random.default_rng(0).choice(sel, max_ellipses, replace=False)

    ip = [a for a in range(3) if a != axis]
    centres = x_mm[np.ix_(sel, ip)]
    sub = Sig_mm[np.ix_(sel, ip, ip)]
    evals, evecs = np.linalg.eigh(sub)
    evals = np.clip(evals, 1e-8, None)
    widths = 2.0 * np.sqrt(evals[:, 1])              # 1-sigma, major axis
    heights = 2.0 * np.sqrt(evals[:, 0])
    angles = np.degrees(np.arctan2(evecs[:, 1, 1], evecs[:, 0, 1]))
    return centres, widths, heights, angles, sel


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #

def random_colours(K: int, seed: int = 0) -> np.ndarray:
    """(K, 3) distinct-ish random colours, one per primitive.

    Deliberately random rather than meaningful: the point of the "soup" views
    is to see primitives *as individual objects*, so neighbouring primitives
    should look unrelated. Any structure you perceive is real structure.
    """
    rng = np.random.default_rng(seed)
    # Sample in HSV with high saturation/value so adjacent primitives contrast.
    h = rng.random(K)
    s = 0.55 + 0.45 * rng.random(K)
    v = 0.65 + 0.35 * rng.random(K)
    return matplotlib.colors.hsv_to_rgb(np.stack([h, s, v], axis=-1))


@torch.no_grad()
def dominant_primitive(fitter, coords: np.ndarray, min_density: float = 1e-4):
    """Which single primitive dominates at each point.

    Returns (ids, covered): the index of the primitive with the largest
    weighted kernel value, and a mask of where total density is non-negligible.

    This is the primitive set's *territory map* -- it shows the effective
    tessellation, which the rendered intensity hides completely because the
    normalised mixture blends everything into smooth anatomy.
    """
    x, Sigma, w, _ = fitter._canonical_state()
    q = torch.as_tensor(coords.reshape(-1, 3), dtype=x.dtype, device=x.device)
    idx = knn_indices(q, x, fitter.cfg.k_neigh)

    eye = torch.eye(3, device=x.device, dtype=x.dtype)
    L = torch.linalg.cholesky(Sigma + 1e-8 * eye)
    diff = (q[:, None, :] - x[idx])[..., None]
    sol = torch.linalg.solve_triangular(L[idx], diff, upper=False)
    g = w[idx] * torch.exp(-0.5 * (sol[..., 0] ** 2).sum(-1))     # (Q, k)

    best = g.argmax(dim=1)
    ids = idx.gather(1, best[:, None])[:, 0]
    covered = g.sum(dim=1) > min_density
    shape = coords.shape[:2]
    return ids.reshape(shape).cpu().numpy(), covered.reshape(shape).cpu().numpy()


def auto_half_extent(subject, length_scale_mm: float, pad_mm: float = 5.0) -> float:
    """Half-width, in mm, that covers the whole volume in the cardiac frame."""
    ijk = np.argwhere(np.ones_like(subject.label, dtype=bool))
    if len(ijk) > 200_000:                     # corners suffice, and it is faster
        step = len(ijk) // 200_000 + 1
        ijk = ijk[::step]
    canon = subject.world_to_canonical(subject.voxel_to_world(ijk.astype(np.float64)),
                                       length_scale_mm) * length_scale_mm
    return float(np.abs(canon).max()) + pad_mm


def _imshow(ax, img, extent, **kw):
    # Grids are built (u, v) but imshow wants (row, col) = (v, u). For an RGB
    # array only the two spatial axes may be swapped -- `.T` would reverse the
    # colour axis too.
    img = np.swapaxes(img, 0, 1) if img.ndim == 3 else img.T
    ax.imshow(img, origin='lower', extent=extent, **kw)
    ax.set_xticks([]); ax.set_yticks([])


def figure_reconstruction(fitter, out_path: Path, half_extent_mm: float | None = None,
                          n: int = 256, sa_offsets_mm=(-25.0, 0.0, 25.0)):
    """Target / reconstruction / error, on true cardiac planes."""
    ls = fitter.cfg.length_scale_mm
    subject = fitter.subject
    if half_extent_mm is None:
        half_extent_mm = auto_half_extent(subject, ls)
    ext = [-half_extent_mm, half_extent_mm] * 2

    planes = [(2, z, f'short axis  z = {z:+.0f} mm') for z in sa_offsets_mm]
    planes.append((1, 0.0, 'long axis  y = 0 mm'))

    fig, axes = plt.subplots(len(planes), 3, figsize=(10, 3.4 * len(planes)))
    for r, (axis, off, title) in enumerate(planes):
        coords = canonical_plane(axis, off, half_extent_mm, n, ls)
        tgt = sample_source(subject, coords, ls)
        rec, _ = render_plane(fitter, coords)

        _imshow(axes[r, 0], tgt, ext, cmap='gray', vmin=-1, vmax=1)
        _imshow(axes[r, 1], rec, ext, cmap='gray', vmin=-1, vmax=1)
        _imshow(axes[r, 2], np.abs(rec - tgt), ext, cmap='inferno', vmin=0, vmax=0.4)

        axes[r, 0].set_ylabel(title, fontsize=9)
        if r == 0:
            for c, t in enumerate(['target', 'reconstruction', '|error|']):
                axes[r, c].set_title(t, fontsize=10)

    fig.suptitle(f'{subject.subject_id} — reconstruction, K = {fitter.model.mu.shape[0]}',
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches='tight')
    plt.close(fig)
    return out_path


def figure_primitives(fitter, out_path: Path, half_extent_mm: float | None = None,
                      n: int = 256, slab_mm: float = 6.0,
                      sa_offsets_mm=(-25.0, 0.0, 25.0)):
    """Where the primitives are: ellipses over anatomy, density, centres."""
    ls = fitter.cfg.length_scale_mm
    subject = fitter.subject
    if half_extent_mm is None:
        half_extent_mm = auto_half_extent(subject, ls)
    ext = [-half_extent_mm, half_extent_mm] * 2

    planes = [(2, z, f'short axis  z = {z:+.0f} mm') for z in sa_offsets_mm]
    planes.append((1, 0.0, 'long axis  y = 0 mm'))

    fig, axes = plt.subplots(len(planes), 3, figsize=(10.5, 3.4 * len(planes)))
    for r, (axis, off, title) in enumerate(planes):
        coords = canonical_plane(axis, off, half_extent_mm, n, ls)
        tgt = sample_source(subject, coords, ls)
        _, dens = render_plane(fitter, coords)

        _imshow(axes[r, 0], tgt, ext, cmap='gray', vmin=-1, vmax=1)
        centres, widths, heights, angles, _ = plane_ellipses(fitter, axis, off, slab_mm)
        for c, wd, ht, an in zip(centres, widths, heights, angles):
            axes[r, 0].add_patch(Ellipse(c, wd, ht, angle=an, fill=False,
                                         edgecolor=PRIMITIVE_COLOUR,
                                         linewidth=0.45, alpha=0.75))
        axes[r, 0].set_xlim(ext[0], ext[1]); axes[r, 0].set_ylim(ext[2], ext[3])

        _imshow(axes[r, 1], dens, ext, cmap='viridis')

        axes[r, 2].set_facecolor('#111111')
        axes[r, 2].scatter(centres[:, 0], centres[:, 1], s=1.6,
                           c=PRIMITIVE_COLOUR, linewidths=0)
        axes[r, 2].set_xlim(ext[0], ext[1]); axes[r, 2].set_ylim(ext[2], ext[3])
        axes[r, 2].set_aspect('equal')
        axes[r, 2].set_xticks([]); axes[r, 2].set_yticks([])

        axes[r, 0].set_ylabel(f'{title}\n({len(centres)} primitives in slab)', fontsize=8)
        if r == 0:
            for c, t in enumerate([f'1-sigma ellipses ({slab_mm:.0f} mm slab)',
                                   'unnormalised density', 'centres']):
                axes[r, c].set_title(t, fontsize=10)

    fig.suptitle(f'{subject.subject_id} — primitives, K = {fitter.model.mu.shape[0]}',
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches='tight')
    plt.close(fig)
    return out_path


def figure_gaussian_soup(fitter, out_path: Path, half_extent_mm: float | None = None,
                         n: int = 384, slab_mm: float = 4.0,
                         sa_offsets_mm=(-25.0, 0.0, 25.0), seed: int = 0):
    """The primitives alone, randomly coloured, with no rendering at all.

    No anatomy underneath, no intensity, no labels. Two views per plane:

      left   every primitive near the plane drawn as a filled 1-sigma ellipse
             in its own random colour -- the Gaussians as discrete objects
      right  the territory map: each point coloured by whichever primitive
             dominates there -- the effective tessellation

    The right panel is the one worth staring at. The rendered reconstruction
    looks like smooth anatomy everywhere, which completely conceals how the
    representation is actually carved up; this shows it directly.
    """
    ls = fitter.cfg.length_scale_mm
    subject = fitter.subject
    if half_extent_mm is None:
        half_extent_mm = auto_half_extent(subject, ls)
    ext = [-half_extent_mm, half_extent_mm] * 2

    K = fitter.model.mu.shape[0]
    colours = random_colours(K, seed=seed)

    planes = [(2, z, f'short axis  z = {z:+.0f} mm') for z in sa_offsets_mm]
    planes.append((1, 0.0, 'long axis  y = 0 mm'))

    fig, axes = plt.subplots(len(planes), 2, figsize=(8.4, 4.1 * len(planes)))
    for r, (axis, off, title) in enumerate(planes):
        coords = canonical_plane(axis, off, half_extent_mm, n, ls)

        # --- left: the primitives as objects ---------------------------------
        ax = axes[r, 0]
        ax.set_facecolor('black')
        centres, widths, heights, angles, sel = plane_ellipses(
            fitter, axis, off, slab_mm, max_ellipses=4000)
        for c, wd, ht, an, gi in zip(centres, widths, heights, angles, sel):
            ax.add_patch(Ellipse(c, wd, ht, angle=an, facecolor=colours[gi],
                                 edgecolor='none', alpha=0.55))
        ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
        ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])

        # --- right: territory map --------------------------------------------
        ids, covered = dominant_primitive(fitter, coords)
        rgb = colours[ids]
        rgb[~covered] = 0.0                       # black where nothing supports
        _imshow(axes[r, 1], rgb, ext)

        axes[r, 0].set_ylabel(f'{title}\n({len(centres)} primitives in slab)', fontsize=8)
        if r == 0:
            axes[r, 0].set_title(f'1-sigma ellipses ({slab_mm:.0f} mm slab)', fontsize=10)
            axes[r, 1].set_title('dominant primitive (territory map)', fontsize=10)

    fig.suptitle(f'{subject.subject_id} — primitives only, no rendering, K = {K}',
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches='tight')
    plt.close(fig)
    return out_path


def figure_scale_histogram(fitter, out_path: Path):
    """Primitive size, anisotropy and weight distributions."""
    ls = fitter.cfg.length_scale_mm
    s_mm = (torch.exp(fitter.model.log_s) * ls).detach().cpu().numpy()
    w = torch.sigmoid(fitter.model.logit_w).detach().cpu().numpy()

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
    axes[0].hist(s_mm.mean(axis=1), bins=60, color=PRIMITIVE_COLOUR)
    axes[1].hist(s_mm.max(axis=1) / np.clip(s_mm.min(axis=1), 1e-6, None),
                 bins=60, range=(1, 6), color=PRIMITIVE_COLOUR)
    axes[2].hist(w, bins=60, range=(0, 1), color=PRIMITIVE_COLOUR)
    axes[0].set_xlabel('mean scale (mm)'); axes[0].set_ylabel('primitives')
    axes[1].set_xlabel('anisotropy (max/min scale)')
    axes[2].set_xlabel('mixture weight')
    fig.suptitle(f'{fitter.subject.subject_id} — primitive statistics', fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches='tight')
    plt.close(fig)
    return out_path


# --------------------------------------------------------------------------- #

def save_all(fitter, out_dir: str | Path, tag: str, volumes: bool = True) -> list[Path]:
    """Every figure, and optionally the NIfTI volumes."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        figure_reconstruction(fitter, out_dir / f'{tag}_recon.png'),
        figure_primitives(fitter, out_dir / f'{tag}_primitives.png'),
        figure_gaussian_soup(fitter, out_dir / f'{tag}_soup.png'),
        figure_scale_histogram(fitter, out_dir / f'{tag}_stats.png'),
    ]
    if volumes:
        paths += save_volumes(fitter, out_dir, tag)
    return paths
