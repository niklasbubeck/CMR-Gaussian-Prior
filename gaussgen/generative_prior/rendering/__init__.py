"""Differentiable rasterisation interface (requires `gsplat`)."""

from .rasteriser import (GsplatRenderer, RendererUnavailable, photometric_loss,
                         render_loss_and_grad, unpack_gaussians)

__all__ = ['GsplatRenderer', 'RendererUnavailable', 'photometric_loss',
           'render_loss_and_grad', 'unpack_gaussians']
