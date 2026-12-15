"""
Differentiable rasterisation interface (Sec. 3.3, 3.6).

FRG needs a 3DGS rasteriser for three things:
  * R_Held, R_Seen -- the timestep-weighted multi-view rendering loss
  * grad_z R_Seen  -- photometric gradient guidance, at train *and* inference
  * final output   -- "can be directly rendered via the 3DGS rasterizer"

No rasteriser ships with this repo. `GsplatRenderer` wraps `gsplat` if it is
installed; otherwise every entry point raises with an actionable message rather
than silently degrading. Training with `--no-render-loss` is possible but Table 3
measures that at -1.83 dB (full) / -1.21 dB (partial), so it is a debugging
mode, not a configuration.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..model.config import SLICES


class RendererUnavailable(RuntimeError):
    pass


def _require_gsplat():
    try:
        import gsplat                                        # noqa: F401
    except ImportError as e:
        raise RendererUnavailable(
            'gsplat is not installed, so the rendering loss and photometric '
            'gradient guidance cannot run. Install with:\n'
            '    pip install gsplat\n'
            'or construct the trainer with render_loss=False to train on the '
            'flow matching term alone (Table 3: -1.83 dB full, -1.21 dB partial).'
        ) from e
    return __import__('gsplat')


def unpack_gaussians(params: torch.Tensor) -> dict[str, torch.Tensor]:
    """(B, N, 14) normalised-parameter tensor -> activated 3DGS attributes.

    The channel layout is the paper's standard parameterisation: mean position,
    log-scale, quaternion rotation, logit-opacity, RGB colour. Activations undo
    the log / logit so the rasteriser gets physical quantities.
    """
    q = params[..., SLICES['quat']]
    return {
        'means': params[..., SLICES['mean']],
        'scales': torch.exp(params[..., SLICES['log_scale']]),
        'quats': q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8),
        'opacities': torch.sigmoid(params[..., SLICES['logit_opacity']]).squeeze(-1),
        'colors': params[..., SLICES['rgb']],
    }


class GsplatRenderer(nn.Module):
    """Differentiable 3DGS rasterisation via `gsplat`."""

    def __init__(self, background: float = 1.0):
        super().__init__()
        self.background = background
        self._gsplat = None

    def _backend(self):
        if self._gsplat is None:
            self._gsplat = _require_gsplat()
        return self._gsplat

    def forward(self, params: torch.Tensor, K: torch.Tensor, w2c: torch.Tensor,
                height: int, width: int) -> torch.Tensor:
        """Render one object from V views.

        Args:
            params: (N, 14) for a single object, in *denormalised* parameter space.
            K:      (V, 3, 3) intrinsics.
            w2c:    (V, 4, 4) world-to-camera.

        Returns:
            (V, 3, H, W) images.
        """
        gs = self._backend()
        g = unpack_gaussians(params[None])
        g = {k: v[0] for k, v in g.items()}

        out, _, _ = gs.rasterization(
            means=g['means'], quats=g['quats'], scales=g['scales'],
            opacities=g['opacities'], colors=g['colors'],
            viewmats=w2c, Ks=K, width=width, height=height,
            backgrounds=torch.full((len(K), 3), self.background,
                                   device=params.device, dtype=params.dtype),
        )
        return out.permute(0, 3, 1, 2)


# --------------------------------------------------------------------------- #
# Photometric loss and its gradient
# --------------------------------------------------------------------------- #

def photometric_loss(rendered: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-view mean L1. Sec. 3.3: "the L1 error between renderings of the
    predicted zhat_1 and both input and ground-truth images"."""
    return (rendered - target).abs().mean(dim=(1, 2, 3))


def render_loss_and_grad(renderer, params: torch.Tensor, K, w2c,
                         target: torch.Tensor, height: int, width: int,
                         need_grad: bool = True):
    """R and, optionally, grad_z R for photometric gradient guidance.

    The gradient is taken w.r.t. the *parameter tensor* the denoiser works in,
    so it can be concatenated to the noisy input as extra channels. It is
    detached afterwards -- Sec. 3.3 describes it as a conditioning signal fed
    back into the model, not a path that the flow matching loss backpropagates
    through a second time.
    """
    if not need_grad:
        rendered = renderer(params, K, w2c, height, width)
        return photometric_loss(rendered, target).mean(), None

    p = params.detach().requires_grad_(True)
    rendered = renderer(p, K, w2c, height, width)
    loss = photometric_loss(rendered, target).mean()
    grad, = torch.autograd.grad(loss, p, create_graph=False)
    return loss.detach(), grad.detach()
