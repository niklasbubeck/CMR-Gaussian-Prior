"""
The image metrics of the implicit baselines are the repository's shared ones (cardiac_eval/metrics.py; conventions in
cardiac_eval/README.md: [0, 1] intensities, PSNR over the sampling region only, SSIM / LPIPS / FID / KID on whole
images black outside it, FID / KID with torch-fidelity(-med) feature extractors). This module keeps the names the
pipelines use:

  psnr(mse)                    PSNR of a mean squared error on the [0, 1] scale (training-batch PSNR, pooled errors)
  ssim, LPIPS, FeatureExtractor, InceptionFeatures, fid, kid
                               cardiac_eval.metrics
  frechet_distance, kernel_inception_distance
                               the older names of fid / kid
"""
from cardiac_eval.metrics import (DATA_RANGE, LPIPS, FeatureExtractor, InceptionFeatures, blackout, fid,  # noqa: F401
                                  kid, psnr_from_mse as psnr, squared_error, ssim)

frechet_distance = fid
kernel_inception_distance = kid
