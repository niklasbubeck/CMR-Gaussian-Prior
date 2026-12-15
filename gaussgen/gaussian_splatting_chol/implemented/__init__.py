"""The Cholesky Gaussian fitter (../original_gaussian_fitting_code, unmodified) run on SAX stacks.

The original modules import each other as the top-level package `gaussian_fitting`; that name is pointed at
the original folder here, so they load exactly as written.

    field.py      SAXGaussianIntensityField: the original GaussianIntensityField + world coordinates, the analytic
                  slice-profile PSF, the render mode (pou / additive), render_points (legacy knn evaluation)
    train.py      the original train() loop, on a SAX stack in world coordinates (fit_stack, TrainConfig)
    train_splat.py  the slice-splatting trainer (whole SAX slices, every Gaussian splatted onto them)
    plane_splat.py  the footprint maths of splatting onto a plane, shared by train_splat.py and render.py
    knn_torch.py  exact torch kNN with the FAISS indexes' interface (fallback without GPU FAISS)
    render.py     the render callback of the shared evaluation (cardiac_eval): every Gaussian splatted onto each
                  plane (default) or the legacy k nearest per pixel; GaussianSet (targets / samples as a
                  renderable field)
    fit.py        fit and evaluate a cohort with the repository's conventions (cardiac_eval metrics, images, W&B):
                  python -m gaussgen.gaussian_splatting_chol.implemented.fit --help
"""

import sys

from .. import original_gaussian_fitting_code as _original

sys.modules.setdefault('gaussian_fitting', _original)

from .field import SAXGaussianIntensityField  # noqa: E402
from .knn_torch import TorchKNN  # noqa: E402
from .render import GaussianSet, psf_of, render_points, renderer, splat_pixels  # noqa: E402
from .train import TrainConfig, fit_stack  # noqa: E402

__all__ = ['SAXGaussianIntensityField', 'TrainConfig', 'fit_stack', 'TorchKNN', 'renderer', 'psf_of', 'GaussianSet',
           'render_points', 'splat_pixels']
