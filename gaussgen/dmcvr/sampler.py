"""Deterministic DDIM over a spaced subset of the training schedule: inversion of an image to its noise code and
sampling back, as `SpacedSampler.ddim_reverse_sample` / `ddim_sample` of the CaLID repository (eta = 0, strength = 1,
no classifier-free guidance). The model predicts noise; the schedule is the training one (1000 steps, betas linear in
sqrt between 0.0015 and 0.0195)."""
from __future__ import annotations

import numpy as np
import torch

N_TRAIN, BETA_START, BETA_END = 1000, 0.0015, 0.0195


def schedule(steps: int, device) -> dict:
    """The spaced schedule of `steps` steps: used original timesteps and the cumulative alphas at them."""
    betas = np.linspace(BETA_START ** 0.5, BETA_END ** 0.5, N_TRAIN, dtype=np.float64) ** 2
    ac_full = np.cumprod(1.0 - betas)
    stride = (N_TRAIN - 1) / (steps - 1) if steps > 1 else 1.0
    ts = sorted({round(i * stride) for i in range(steps)})                  # space_timesteps(N_TRAIN, str(steps))
    assert len(ts) == steps
    ac = ac_full[ts]
    f = lambda a: torch.tensor(a, dtype=torch.float32, device=device)
    return dict(t=ts, ac=f(ac), ac_prev=f(np.append(1.0, ac[:-1])), ac_next=f(np.append(ac[1:], 0.0)),
                recip=f(np.sqrt(1.0 / ac)), recipm1=f(np.sqrt(1.0 / ac - 1)))


def _eps_x0(model, x, t, i, cond, s, clip):
    ts = torch.full((len(x),), t, device=x.device, dtype=torch.long)
    eps = model(x, ts, cond=cond)
    x0 = s['recip'][i] * x - s['recipm1'][i] * eps
    if clip:
        x0 = x0.clamp(-1, 1)
    return (s['recip'][i] * x - x0) / s['recipm1'][i], x0                    # eps re-derived from the clipped estimate


@torch.no_grad()
def ddim_invert(model, x0, cond, steps: int = 20, clip: bool = True):
    """The noise code x_T of images x0 under their condition (DDIM reverse ODE)."""
    s = schedule(steps, x0.device)
    x = x0
    for i, t in enumerate(s['t']):
        eps, p = _eps_x0(model, x, t, i, cond, s, clip)
        x = p * s['ac_next'][i].sqrt() + (1 - s['ac_next'][i]).sqrt() * eps
    return x


@torch.no_grad()
def ddim_sample(model, xT, cond, steps: int = 20, clip: bool = True):
    """Images from noise codes xT under a condition (DDIM, eta = 0)."""
    s = schedule(steps, xT.device)
    x = xT
    for i in reversed(range(steps)):
        eps, p = _eps_x0(model, x, s['t'][i], i, cond, s, clip)
        x = p * s['ac_prev'][i].sqrt() + (1 - s['ac_prev'][i]).sqrt() * eps
    return x


def slerp(a, b, alpha: float):
    """Spherical linear interpolation of two noise codes (the angle is taken over the whole batch, as in the
    repository's SphericalLinearInterpolator)."""
    na, nb = torch.nn.functional.normalize(a.reshape(-1), dim=0), torch.nn.functional.normalize(b.reshape(-1), dim=0)
    theta = torch.arccos((na * nb).sum())
    return ((torch.sin((1 - alpha) * theta) * a.reshape(-1) + torch.sin(alpha * theta) * b.reshape(-1)) / torch.sin(theta)).view(-1, *a.shape[1:])
