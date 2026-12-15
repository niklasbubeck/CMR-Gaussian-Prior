"""Architecture: the denoising transformer and how images become tokens."""

from .config import (C_GAUSSIAN, CHANNEL_NAMES, SLICES, FRGConfig)
from .conditioning import ImageConditioner, plucker_rays, sincos_2d
from .dit import FRGDenoiser
from .layers import DiTBlock, GEGLU, RMSNorm, TimestepEmbedding
from .tokens import patchify, unpatchify

__all__ = ['FRGConfig', 'C_GAUSSIAN', 'CHANNEL_NAMES', 'SLICES',
           'FRGDenoiser', 'ImageConditioner', 'plucker_rays', 'sincos_2d',
           'DiTBlock', 'RMSNorm', 'GEGLU', 'TimestepEmbedding', 'patchify', 'unpatchify']
