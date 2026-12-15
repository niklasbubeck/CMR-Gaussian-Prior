"""
GaussGen: a flow-matching generative prior over 3D Gaussian sets for sparse-view cardiac MR reconstruction.

  `gaussian_splatting`   fits Gaussians to MR slice stacks / volumes and packs them as training targets.
  `generative_prior`     the generative model. Its core (model, flow, training, rendering) follows the
                         Free-Range Gaussians paper (arXiv:2604.04874) and imports nothing from the rest of the
                         package; `generative_prior/cardiac` is the adaptation (datasets, slice conditioning, slice
                         renderer with the PSF, probes) and builds on `gaussian_splatting` and `evaluation`.
  `evaluation`           metrics, the held-out-slice protocol (keep-k) and the 8K-run helpers.
  `calid`                wrapper around the external CaLID baseline (code and weights not included).
  `paths`                every data location, from environment variables (see docs/data.md).
"""

__all__ = ['gaussian_splatting', 'generative_prior', 'evaluation', 'paths']
