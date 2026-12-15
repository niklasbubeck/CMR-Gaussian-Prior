"""
Loading, segmentation cleanup and cardiac frame fitting for the densified
volumes in `data/superresolution/`.

Each subject is a single-phase (3D) dense reconstruction from the diffusion
densification model plus a 4-label segmentation. This module prepares one
subject for a static primitive fit:

  1. load intensity + label, keep the voxel -> world affine
  2. drop stray connected components from the segmentation
  3. fit the cardiac frame that `model/gaussians3d.py` assumes:
     +z along the long axis pointing base -> apex, +x toward the RV
  4. expose the whole volume as query points in normalised coordinates

The segmentation is used as *geometry only* -- to fit the frame and to weight
initialisation. It is not modelled, supervised or measured.

Step 3 is load-bearing. Primitives are stored in cardiac coordinates, so the
frame *is* the coordinate system: a subject fitted in a wrong frame has its
primitives expressed in a different basis from every other subject's, and the
generative prior has no way to reconcile that -- it sees a mirrored or rotated
heart as a legitimate sample. `report['frame']['area_ratio']` near 1 means the
base/apex heuristic did not separate cleanly and the subject should be checked
before it enters a training set.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy import ndimage

from .frame import fit_cardiac_frame, largest_component
from .labels import LABEL_NAMES, LV, MYO, RV


# --------------------------------------------------------------------------- #
# Subject container
# --------------------------------------------------------------------------- #

@dataclass
class Subject:
    """One prepared subject.

    Attributes:
        intensity: (X, Y, Z) float32, already normalised to [-1, 1] on disk.
        label:     (X, Y, Z) int64 in {0..3}, stray components removed.
        affine:    (4, 4) voxel -> world (mm).
        zooms:     (3,) voxel size in mm.
        R:         (3, 3) world -> cardiac rotation; rows are the cardiac axes.
        origin:    (3,) world mm, the LV cavity centroid.
        report:    cleanup and frame-fitting diagnostics.
    """

    subject_id: str
    intensity: np.ndarray
    label: np.ndarray
    affine: np.ndarray
    zooms: np.ndarray
    R: np.ndarray
    origin: np.ndarray
    report: dict

    # ------------------------------------------------------------- geometry --
    @property
    def voxel_volume_ml(self) -> float:
        return float(np.prod(self.zooms)) / 1000.0

    def voxel_to_world(self, ijk: np.ndarray) -> np.ndarray:
        """(N, 3) voxel indices -> (N, 3) world mm."""
        return ijk @ self.affine[:3, :3].T + self.affine[:3, 3]

    def world_to_canonical(self, xyz: np.ndarray, length_scale_mm: float) -> np.ndarray:
        """(N, 3) world mm -> (N, 3) normalised cardiac coordinates."""
        return (xyz - self.origin) @ self.R.T / length_scale_mm

    # --------------------------------------------------------------- points --
    def volume_points(self, length_scale_mm: float, device='cpu'):
        """Every voxel as a query point, with its target intensity.

        Returns:
            coords: (Q, 3) float32 normalised cardiac coordinates.
            inten:  (Q,)   float32 target intensity.
            ijk:    (Q, 3) int64 voxel indices, for scattering renders back.
        """
        ijk = np.argwhere(np.ones_like(self.label, dtype=bool))
        world = self.voxel_to_world(ijk.astype(np.float64))
        coords = self.world_to_canonical(world, length_scale_mm)
        inten = self.intensity.reshape(-1)
        to = lambda a, d: torch.as_tensor(a, dtype=d, device=device)
        return (to(coords, torch.float32), to(inten, torch.float32),
                to(ijk, torch.int64))


# --------------------------------------------------------------------------- #
# Segmentation cleanup
# --------------------------------------------------------------------------- #

def clean_labels(label: np.ndarray, keep_fraction: float = 0.05) -> tuple[np.ndarray, dict]:
    """Keep only the dominant connected component of each foreground label.

    The raw segmentations carry substantial debris -- one subject has 71
    disconnected myocardium components, 55 of them under 50 voxels. Initialising
    primitives from those scatters capacity into noise.

    A component survives if it is at least `keep_fraction` of the largest one,
    which keeps genuinely bifurcated structures (the RV can split across the
    moderator band) while dropping speckle.

    Returns the cleaned label map and a per-label report. A large
    `removed_fraction` means the segmentation is unreliable for that subject --
    exclude it rather than quietly fitting to debris.
    """
    out = np.zeros_like(label)
    report = {}
    for L in (LV, MYO, RV):
        mask = label == L
        n_before = int(mask.sum())
        if n_before == 0:
            report[LABEL_NAMES[L]] = {'voxels_before': 0, 'voxels_after': 0,
                                      'components': 0, 'kept': 0, 'removed_fraction': 0.0}
            continue
        comp, n_comp = ndimage.label(mask)
        sizes = np.bincount(comp.ravel())[1:]
        keep = np.nonzero(sizes >= max(1.0, keep_fraction * sizes.max()))[0] + 1
        surviving = np.isin(comp, keep)
        out[surviving] = L
        n_after = int(surviving.sum())
        report[LABEL_NAMES[L]] = {
            'voxels_before': n_before, 'voxels_after': n_after,
            'components': int(n_comp), 'kept': int(len(keep)),
            'removed_fraction': round(1.0 - n_after / n_before, 4),
        }
    return out, report


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #

VOLUME_NAME = 'superresolution.nii'
SEG_NAME = 'superresolution_segmentation.nii'


def load_subject(subject_dir: str | Path, keep_fraction: float = 0.05,
                 volume_name: str = VOLUME_NAME,
                 seg_name: str = SEG_NAME) -> Subject:
    """Load, clean the segmentation and fit the cardiac frame for one subject.

    Fitting always covers the whole volume. The segmentation is read only to fit
    the frame and to weight initialisation -- it is not modelled or measured.

    File names are arguments because densified volumes are written under
    different names depending on where they came from: the released set uses
    `superresolution*.nii`, `gaussgen/calid` writes `dense_synth_*_sa_ED_cropped.nii.gz`.
    Nothing else about the two differs.
    """
    subject_dir = Path(subject_dir)
    img = nib.load(subject_dir / volume_name)
    seg = nib.load(subject_dir / seg_name)

    intensity = np.asarray(img.get_fdata(), dtype=np.float32)
    raw_label = np.asarray(seg.get_fdata()).round().astype(np.int64)
    affine = np.asarray(img.affine, dtype=np.float64)
    zooms = np.asarray(img.header.get_zooms()[:3], dtype=np.float64)

    label, cleanup = clean_labels(raw_label, keep_fraction=keep_fraction)
    R, origin, frame = fit_cardiac_frame(label, affine)

    report = {
        'shape': list(intensity.shape),
        'zooms_mm': np.round(zooms, 4).tolist(),
        'n_voxels': int(intensity.size),
        'foreground_voxels': int((label > 0).sum()),
        'cleanup': cleanup,
        'frame': frame,
    }
    return Subject(subject_dir.name, intensity, label, affine, zooms,
                   R, origin, report)


def list_subjects(data_root: str | Path,
                  volume_name: str = VOLUME_NAME) -> list[Path]:
    """Subject directories under `data_root` carrying `volume_name`, sorted."""
    data_root = Path(data_root)
    return sorted(p for p in data_root.iterdir()
                  if p.is_dir() and (p / volume_name).exists())
