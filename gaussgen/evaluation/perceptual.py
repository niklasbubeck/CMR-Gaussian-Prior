"""LPIPS in 2.5D (a paired perceptual distance between two volumes, per orientation and averaged): the repository's
shared implementation (cardiac_eval.metrics.lpips_2_5d; volumes in [0, 1], optionally blacked out outside a mask).
FID compares two *sets* as distributions; LPIPS compares a *pair* -- this reconstruction against this reference -- so
it is a per-subject number and sits alongside MAE and PSNR."""
from cardiac_eval.metrics import ORIENTATIONS, lpips_2_5d  # noqa: F401

__all__ = ['lpips_2_5d', 'ORIENTATIONS']
