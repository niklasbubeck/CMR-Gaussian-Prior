"""
cardiac_eval: the evaluation every method of this repository shares (implicit_baselines, gaussgen) -- intensity and
region conventions, metrics, held-out-slice protocols, the logged images and W&B logging. See README.md.

  data       sax (SaxSet: the preprocessed SAX / LA images in [0, 1], sampling regions, evaluation planes), subjects
             (split lists, selection), psf (the slice profile), planes (pixel world positions + PSF offsets)
  scoring    metrics (PSNR region only; SSIM, LPIPS, FID / KID on whole images), holdout (none, every<K> -- every2 is the
             protocol --, stride<K>, keep<N>; the linear-interpolation reference), evaluation (the Evaluator: any model through a
             render callback), cohort (statistics over subjects, pooled FID / KID)
  output     images (labelled montages, metrics burnt in), volume (whole-subject stills / videos / NIfTI), curves
             (learning curves), files (configs, checkpoints, CSV logs), wandb_log (WandbRun, naming)
             (W&B maintenance: regroup, backfill), cli (argparse types)
"""
from . import holdout, images, metrics, wandb_log  # noqa: F401
from .holdout import Holdout  # noqa: F401
from .metrics import DATA_RANGE, DEFAULT_EXTRACTOR, blackout, psnr, ssim  # noqa: F401
