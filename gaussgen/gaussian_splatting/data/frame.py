"""
Fitting the cardiac frame assumed throughout `model/gaussians.py`.

+z  long axis, base -> apex
+x  toward the RV, in the short-axis plane
+y  z cross x, completing a right-handed frame

Load-bearing: every primitive is stored in this frame
from this convention, so a wrong frame silently corrupts every strain number
downstream.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from .labels import LV, MYO, RV



def largest_component(mask: np.ndarray) -> np.ndarray:
    """The single biggest connected component of a boolean mask."""
    if not mask.any():
        return mask
    comp, n = ndimage.label(mask)
    if n <= 1:
        return mask
    sizes = np.bincount(comp.ravel())[1:]
    return comp == (int(sizes.argmax()) + 1)


def fit_cardiac_frame(label: np.ndarray, affine: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Fit the frame convention assumed throughout `gaussians.py`.

    +z  long axis, pointing base -> apex
    +x  toward the RV, in the short-axis plane (an anatomical azimuthal
        reference, so circumferential strain is comparable across subjects)
    +y  z cross x, completing a right-handed frame

    The long axis is the principal direction of LV cavity + myocardium. Base
    and apex are disambiguated by the LV cavity cross-sectional area profile:
    the apical end is narrow. That is a heuristic -- `report['area_ratio']`
    near 1 means it did not separate cleanly and the frame needs checking.

    Returns:
        R:      (3, 3) world -> cardiac rotation, rows are the cardiac axes.
        origin: (3,) world mm, the LV cavity centroid.
        report: diagnostics.
    """
    def to_world(ijk):
        return ijk.astype(np.float64) @ affine[:3, :3].T + affine[:3, 3]

    # Frame fitting uses only the dominant component of each structure. The
    # cleanup in `clean_labels` deliberately keeps secondary components, since
    # they can be real anatomy; but a blob 5% the size of the LV sitting in the
    # atrium drags the principal axis and wrecks the base/apex heuristic. Every
    # subject whose LV extent came out implausible (>150 mm against a normal
    # long axis of 80-100 mm) was this, not a genuinely elongated ventricle.
    lv_w = to_world(np.argwhere(largest_component(label == LV)))
    myo_w = to_world(np.argwhere(largest_component(label == MYO)))
    rv_w = to_world(np.argwhere(largest_component(label == RV)))
    if len(lv_w) == 0 or len(myo_w) == 0:
        raise ValueError('cannot fit cardiac frame: LV cavity or myocardium is empty')

    origin = lv_w.mean(axis=0)

    ventricle = np.concatenate([lv_w, myo_w])
    centred = ventricle - ventricle.mean(axis=0)
    _, sv, vt = np.linalg.svd(centred, full_matrices=False)
    axis = vt[0]

    # Base/apex: bin the LV cavity along the axis and compare end areas.
    proj = (lv_w - origin) @ axis
    n_bins = 12
    lo, hi = float(proj.min()), float(proj.max())
    bins = np.clip(((proj - lo) / max(hi - lo, 1e-6) * n_bins).astype(int), 0, n_bins - 1)
    counts = np.bincount(bins, minlength=n_bins).astype(float)
    low_end, high_end = counts[:3].sum(), counts[-3:].sum()
    if low_end < high_end:
        # The narrow (apical) end is currently at -axis; flip so +z points to it.
        axis = -axis
        proj = -proj
        low_end, high_end = high_end, low_end

    # +x toward the RV, projected into the short-axis plane.
    if len(rv_w) > 0:
        d = rv_w.mean(axis=0) - origin
    else:  # degenerate fallback: any direction orthogonal to the long axis
        d = np.array([1.0, 0.0, 0.0])
    d = d - (d @ axis) * axis
    norm = np.linalg.norm(d)
    if norm < 1e-6:
        helper = np.array([1.0, 0.0, 0.0])
        if abs(helper @ axis) > 0.9:
            helper = np.array([0.0, 1.0, 0.0])
        d = helper - (helper @ axis) * helper.dot(axis) * axis
        norm = np.linalg.norm(d)
    x_hat = d / norm
    y_hat = np.cross(axis, x_hat)

    R = np.stack([x_hat, y_hat, axis])
    if np.linalg.det(R) < 0:  # keep the frame right-handed
        R[1] = -R[1]

    report = {
        'long_axis_world': np.round(axis, 4).tolist(),
        'origin_world_mm': np.round(origin, 2).tolist(),
        'principal_sigma_mm': np.round(sv / np.sqrt(len(centred)), 2).tolist(),
        'lv_extent_along_axis_mm': round(float(proj.max() - proj.min()), 1),
        # >1 means the base end is wider than the apex end, as it should be.
        # Near 1 means the heuristic did not separate the ends.
        'area_ratio': round(float(max(low_end, high_end) / max(min(low_end, high_end), 1.0)), 2),
        'det_R': round(float(np.linalg.det(R)), 6),
    }
    return R, origin, report


