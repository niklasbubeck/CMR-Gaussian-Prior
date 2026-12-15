"""
Training loop (Sec. 3.5).

"We use AdamW with a learning rate of 1e-4, cosine decay to 5e-6, and 2,000
warmup steps." One stage at the full K; the paper's coarse-to-fine curriculum
is not used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn

from ..model.config import FRGConfig
from ..flow.matching import combined_loss, interpolate, sample_timesteps
from ..rendering.rasteriser import render_loss_and_grad


def lr_lambda(step: int, cfg: FRGConfig) -> float:
    """Linear warmup, then either cosine decay to `lr_min` or a flat hold.

    Warmup is kept in both cases. It is not cosmetic here: L_FM carries a
    1/(1-t)^2 factor, so the first steps can see very large gradients, and
    starting at full learning rate risks diverging before the clip settles.
    """
    if step < cfg.warmup_steps:
        return step / max(cfg.warmup_steps, 1)
    if getattr(cfg, 'lr_schedule', 'cosine') == 'constant':
        return 1.0
    prog = (step - cfg.warmup_steps) / max(cfg.total_steps - cfg.warmup_steps, 1)
    prog = min(max(prog, 0.0), 1.0)
    floor = cfg.lr_min / cfg.lr
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * prog))


def build_optimizer(model: nn.Module, cfg: FRGConfig):
    """AdamW with no weight decay on norms, biases or the register tokens."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim <= 1 or 'registers' in name else decay).append(p)
    opt = torch.optim.AdamW(
        [{'params': decay, 'weight_decay': cfg.weight_decay},
         {'params': no_decay, 'weight_decay': 0.0}], lr=cfg.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_lambda(s, cfg))
    return opt, sched


@dataclass
class Batch:
    """One training batch.

    z1:      (B, N, C) ground-truth Gaussians, normalised.
    images:  (B, V, 3, H, W) input views.
    K, c2w:  camera parameters for those views.
    held:    optional dict(images, K, w2c) of held-out views for R_Held.
    seen:    optional dict(images, K, w2c) of the *observed* views for R_Seen.
    """
    z1: torch.Tensor
    images: torch.Tensor
    K: torch.Tensor
    c2w: torch.Tensor
    held: dict | None = None
    seen: dict | None = None


class FRGTrainer:
    """One optimisation step of Free-Range Gaussians."""

    def __init__(self, denoiser, conditioner, cfg: FRGConfig,
                 renderer=None, normaliser=None, device='cuda'):
        self.denoiser = denoiser
        self.conditioner = conditioner
        self.cfg = cfg
        self.renderer = renderer
        self.normaliser = normaliser
        self.device = device
        params = list(denoiser.parameters()) + list(conditioner.proj.parameters())
        self.opt, self.sched = build_optimizer(
            nn.ModuleList([denoiser, conditioner]), cfg)
        self.step_count = 0

    # ------------------------------------------------------------ one step --
    def step(self, batch: Batch) -> dict:
        cfg = self.cfg
        z1 = batch.z1
        B = z1.shape[0]

        t = sample_timesteps(B, self.device, cfg.timestep_schedule)
        eps = torch.randn_like(z1)
        z_t = interpolate(z1, eps, t)

        image_tokens = self.conditioner(batch.images, batch.K, batch.c2w)

        # Sec. 3.3: unconditional branch for classifier-free guidance -- image
        # features are zeroed for a random 10% of samples.
        if cfg.cfg_dropout > 0:
            drop = torch.rand(B, device=self.device) < cfg.cfg_dropout
            image_tokens = image_tokens * (~drop).view(B, 1, 1).to(image_tokens.dtype)

        # Sec. 3.3: the photometric gradient is concatenated to the noisy input
        # during training as well as inference.
        render_grad = None
        if cfg.concat_render_grad and self.renderer is not None and batch.seen:
            render_grad = self._seen_gradient(z_t, batch.seen)

        zhat1 = self.denoiser(z_t, t, image_tokens, render_grad)

        r_held, r_seen = None, None
        if self.renderer is not None:
            r_held = self._render_error(zhat1, batch.held) if batch.held else None
            r_seen = self._render_error(zhat1, batch.seen) if batch.seen else None

        loss, parts = combined_loss(zhat1, z_t, z1, eps, t, r_held, r_seen, cfg)

        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.denoiser.parameters(), 1.0)
        self.opt.step()
        self.sched.step()
        self.step_count += 1

        parts['lr'] = self.sched.get_last_lr()[0]
        return parts

    # -------------------------------------------------------------- render --
    def _denorm(self, z):
        return self.normaliser.denormalise(z) if self.normaliser is not None else z

    def _render_error(self, zhat1, views) -> torch.Tensor:
        """Per-sample L1 over a view set, differentiable w.r.t. zhat1."""
        errs = []
        for b in range(zhat1.shape[0]):
            img = self.renderer(self._denorm(zhat1[b]), views['K'][b],
                                views['w2c'][b], views['images'].shape[-2],
                                views['images'].shape[-1])
            errs.append((img - views['images'][b]).abs().mean())
        return torch.stack(errs)

    @torch.no_grad()
    def _seen_gradient(self, z_t, seen) -> torch.Tensor:
        grads = []
        for b in range(z_t.shape[0]):
            with torch.enable_grad():
                _, g = render_loss_and_grad(
                    self.renderer, self._denorm(z_t[b]), seen['K'][b],
                    seen['w2c'][b], seen['images'][b],
                    seen['images'].shape[-2], seen['images'].shape[-1],
                    need_grad=True)
            if self.normaliser is not None:
                g = g * self.normaliser.std
            grads.append(g)
        return torch.stack(grads)
