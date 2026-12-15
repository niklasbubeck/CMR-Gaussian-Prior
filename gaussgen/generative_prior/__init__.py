"""
Free-Range Gaussians (Shabanov et al., arXiv:2604.04874v1), implemented from the
paper. No official code release exists at time of writing.

This is a faithful transcription, with no adaptation to cardiac data: the
Gaussian parameterisation is the paper's C = 14 (mean, log-scale, quaternion,
logit-opacity, **RGB**), conditioning is posed multi-view RGB images through
frozen DINOv2 plus Plucker rays, and supervision is photometric.

What you run
------------
  python -m gaussgen.generative_prior.scripts.selftest          36 structural checks
  python -m gaussgen.generative_prior.scripts.train_cardiac     the cardiac PoC
  python -m gaussgen.generative_prior.scripts.evaluate          sample a checkpoint
  python -m gaussgen.generative_prior.scripts.diagnose          is conditioning used?

Module map
----------
  model/       config.py   every hyperparameter, tagged with its section
               layers.py   RMSNorm, QK-normed attention, AdaLN, GEGLU, DiT block
               dit.py      the denoiser                             (Sec. 3.4)
               conditioning.py  DINOv2 + positional + RGB + Plucker (Sec. 3.4)
  flow/        matching.py probability path, losses, Euler sampler
                                                       (Sec. 3.1/3.3/3.6)
               guidance.py CFG + photometric gradient guidance      (Sec. 3.3)
  rendering/   rasteriser.py  3DGS rasteriser interface (needs `gsplat`)
  training/    loop.py     training loop                            (Sec. 3.5)
  scripts/     the entry points above
  cardiac/     the adaptation -- the ONLY part that is not faithful to the paper

The two ideas worth holding on to
---------------------------------
1. **Correspondence by construction.** Flow matching interpolates between a
   *specific* ground-truth set and noise with the ordering kept fixed, so
   permutation-invariant losses (Chamfer, EMD) are never needed. This is what
   frees the Gaussians from any pixel or voxel grid.
2. **Two token streams, opposite requirements.** Image tokens get Plucker rays
   and positional embeddings because their order is meaningful. Gaussian tokens
   get no positional encoding at all, because theirs is not.

What is not implemented
-----------------------
* The rasteriser. `gsplat` is not installed here; `render.py` wraps it and
  raises actionably if missing. Without it the rendering loss and photometric
  gradient guidance are unavailable (Table 3: -1.83 dB and -0.40 dB).
* Objaverse data loading and the 40-view render pipeline.
"""

from .flow import Guidance, ParameterNormaliser
from .model import (C_GAUSSIAN, CHANNEL_NAMES, SLICES, FRGConfig, FRGDenoiser,
                    ImageConditioner, patchify, plucker_rays, unpatchify)

__all__ = [
    'FRGConfig', 'C_GAUSSIAN', 'CHANNEL_NAMES', 'SLICES',
    'FRGDenoiser', 'ImageConditioner', 'plucker_rays',
    'Guidance', 'ParameterNormaliser',
    'patchify', 'unpatchify',
]
