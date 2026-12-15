"""Evaluation: whole-image metrics on volumes rendered on a subject's own grid (never parameter distances), the
held-out-slice protocol (keep-k, k = 2 / 4 / 6)."""

from .fidelity import fid_2_5d, write_nifti_set
from .perceptual import lpips_2_5d
from .volume import render_to_grid, volume_scores

__all__ = ['render_to_grid', 'volume_scores', 'fid_2_5d', 'write_nifti_set', 'lpips_2_5d']
