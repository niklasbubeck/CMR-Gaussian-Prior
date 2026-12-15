"""PSNR, SSIM and LPIPS: the repository's shared metrics (cardiac_eval/metrics.py; conventions in cardiac_eval/README.md).

Every evaluation that reports PSNR should report these three side by side: PSNR is a pixel-wise error, SSIM measures
local structure, LPIPS (learned perceptual distance, AlexNet features) tracks what a reader would call blurred or
wrong-looking.

Conventions (shared with the INR baselines):
  * intensities in [0, 1], data range 1 -- remap predictions and references to [0, 1] before calling;
  * a mask restricts PSNR exactly (region pixels only); SSIM and LPIPS, being windowed / convolutional, score the
    whole image with both images blacked out outside the mask;
  * 3D volumes: per-slice 2D SSIM / LPIPS averaged over the slices (volume_metrics).
"""
from cardiac_eval.metrics import image_metrics, lpips2d, psnr, ssim2d, volume_metrics  # noqa: F401

__all__ = ['psnr', 'ssim2d', 'lpips2d', 'image_metrics', 'volume_metrics', 'to_unit']


def to_unit(x):
    """[-1, 1] (the LMDB slices and densified volumes) -> [0, 1], the metrics' convention: (x + 1) / 2."""
    return (x + 1) / 2
