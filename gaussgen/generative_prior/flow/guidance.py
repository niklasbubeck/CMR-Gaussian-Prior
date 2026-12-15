"""
Inference-time guidance (Sec. 3.3).

Two mechanisms, both applied at every denoising step (Sec. 3.6).

**Classifier-free guidance.** "we train the model to produce unconditional
output by zeroing out the image features with probability 10% during training.
Then, at inference time, the guided prediction is
zhat_1^guided = zhat_1^uncond + s * (zhat_1^cond - zhat_1^uncond), where s > 1."

**Photometric gradient guidance.** "At each denoising step, we compute
grad_z R_Seen, the gradient of the photometric loss with respect to the Gaussian
parameters. These per-Gaussian gradients are then concatenated to the noisy
inputs as additional channels. [...] This is done during both training and
inference. During inference, we additionally incorporate these gradients in the
Euler update with a guidance scale lambda_PG."

Note the gradient is w.r.t. R_Seen only -- the *observed* input views. Held-out
views are supervision, not something the sampler is allowed to steer toward.
"""

from __future__ import annotations

import torch

from ..rendering.rasteriser import render_loss_and_grad


class Guidance:
    """Bundles CFG and photometric gradient guidance for the sampler."""

    def __init__(self, cfg, renderer=None, seen_views=None, normaliser=None):
        """
        Args:
            cfg:        FRGConfig.
            renderer:   a `GsplatRenderer`, or None to disable gradient guidance.
            seen_views: dict(images=(B,V,3,H,W), K=(B,V,3,3), w2c=(B,V,4,4)) --
                        the *observed* input views.
            normaliser: object with `denormalise(z)`, since the denoiser works in
                        standardised parameter space but the rasteriser needs
                        physical values.
        """
        self.cfg = cfg
        self.renderer = renderer
        self.seen = seen_views
        self.normaliser = normaliser

    # ------------------------------------------------------------------ CFG --
    def _cfg_predict(self, denoiser, z, t, image_tokens, render_grad):
        cond = denoiser(z, t, image_tokens, render_grad)
        if self.cfg.cfg_scale == 1.0 or image_tokens is None:
            return cond
        uncond = denoiser(z, t, None, render_grad)
        return uncond + self.cfg.cfg_scale * (cond - uncond)

    # --------------------------------------------------------- gradient PG --
    def _photometric_grad(self, z):
        """grad_z R_Seen, in the denoiser's normalised parameter space."""
        if self.renderer is None or self.seen is None:
            return None

        grads = []
        for b in range(z.shape[0]):
            params = z[b]
            if self.normaliser is not None:
                params = self.normaliser.denormalise(params)
            _, g = render_loss_and_grad(
                self.renderer, params,
                self.seen['K'][b], self.seen['w2c'][b], self.seen['images'][b],
                height=self.seen['images'].shape[-2],
                width=self.seen['images'].shape[-1], need_grad=True)
            # Chain back through the normalisation so the gradient lives in the
            # same space as z.
            if self.normaliser is not None and g is not None:
                g = g * self.normaliser.std
            grads.append(g)
        return torch.stack(grads) if grads[0] is not None else None

    # -------------------------------------------------------------- public --
    def predict(self, denoiser, z, t, image_tokens):
        """One guided prediction step.

        Returns (zhat_1, grad_seen); `grad_seen` is None when gradient guidance
        is unavailable, and the sampler then skips the extra Euler term.
        """
        grad = self._photometric_grad(z) if self.cfg.concat_render_grad else None
        zhat1 = self._cfg_predict(denoiser, z, t, image_tokens, grad)
        return zhat1, grad


class ParameterNormaliser:
    """Per-parameter mean/std over the training set (Sec. 3.1).

    "We normalize each parameter independently using per-parameter mean and
    standard deviation computed over the training set."

    This matters because the flow matching prior is isotropic: without it, a
    channel with small spread is swamped by noise while a wide one is barely
    perturbed.
    """

    def __init__(self, mean: torch.Tensor, std: torch.Tensor):
        self.mean, self.std = mean, std

    def normalise(self, x):
        return (x - self.mean) / self.std

    def denormalise(self, z):
        return z * self.std + self.mean

    @classmethod
    def from_dataset(cls, params: torch.Tensor, eps: float = 1e-6):
        """params: (M, N, C) over the training split."""
        flat = params.reshape(-1, params.shape[-1])
        std = flat.std(0)
        return cls(flat.mean(0), torch.where(std < eps, torch.ones_like(std), std))

    def to(self, device):
        return ParameterNormaliser(self.mean.to(device), self.std.to(device))
