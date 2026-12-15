"""
Cardiac adaptation of Free-Range Gaussians.

Everything domain-specific lives here; the modules above stay faithful to the
paper. Three things change, and only these three:

  D = 12 not 14        MR intensity is one channel; there is no RGB.
  slice geometry       position + normal + thickness in the cardiac frame,
                       replacing Plucker rays. An MR slice is a thick planar
                       sample, not a perspective ray.
  grayscale -> DINOv2  slices are replicated to 3 channels with ImageNet
                       statistics, since a frozen pretrained encoder beats
                       learning one from 12 subjects.

This subpackage is the only place in `generative_prior` allowed to import from
`gaussian_splatting` or read cardiac files.
"""

from .conditioning import SliceConditioner
from .data import CardiacSparseDataset, slice_geometry

__all__ = ['CardiacSparseDataset', 'SliceConditioner', 'slice_geometry']
