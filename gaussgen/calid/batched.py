"""
A batched replacement for `Calid.upsample`.

`Calid.upsample` walks the slice axis one gap at a time, so every model call
runs at batch size 1, and it re-encodes and re-inverts each interior slice twice
-- once as the `next` of gap i, once as the `prev` of gap i+1. Measured on an
A6000:

    2D model, UNet+ControlNet forward     3D model
      batch  1   31.4 ms  31.38 ms/item     98.1 ms  98.12 ms/item
      batch  4   32.1 ms   8.03   3.91x    342.6 ms  85.66    1.15x
      batch 32  125.8 ms   3.93   7.98x

Batch 4 costs the same wall-clock as batch 1 on the 2D model: the GPU is idle.
The 3D model gains little, because one item of (3, 32, 128, 128) already
saturates it -- but the redundant inversions are worth ~1.43x on both.

This module keeps the algorithm identical and changes only how work is grouped:

    encode + invert all S slices once      (was 2(S-1) times, batch 1)
    interpolate all S-1 adjacent pairs     (vectorised)
    sample all S-1 midpoints in one batch  (was S-1 calls, batch 1)

DDIM is deterministic, so this is numerically equivalent up to floating-point
associativity -- `verify_matches_reference` checks that.
"""

from __future__ import annotations

import torch


def _chunks(n: int, size: int | None):
    if not size or size >= n:
        yield slice(0, n)
        return
    for a in range(0, n, size):
        yield slice(a, min(a + size, n))


@torch.no_grad()
def _encode_and_invert(model, sampler, stack, device, steps, strength,
                       clip_denoised, max_batch):
    """VAE-encode and DDIM-invert every slice exactly once.

    Each slice is self-conditioned (`prev = next = itself`), which is what the
    reference does when inverting an endpoint.
    """
    xs, xts = [], []
    for sl in _chunks(stack.shape[0], max_batch):
        part = stack[sl]
        b = part.shape[0]
        x = model.vae_encode(part)
        cond = model.prepare_condition(
            dict(current=None, prev=part, next=part, text_embed=[''] * b),
            mode=model.mode)
        model.control_scales = [1.0] * 13
        xt = sampler.ddim_reverse_sample(
            model, device, steps=steps, batch_size=b, cond=cond, uncond=None,
            cfg_scale=1.0, cond_fn=None, x=x, clip_denoised=clip_denoised,
            strength=strength)['out']
        xs.append(x)
        xts.append(xt)
    return torch.cat(xs, 0), torch.cat(xts, 0)


@torch.no_grad()
def batched_upsample(model, sampler, interpolator, sa, device, *, scale=1,
                     steps=8, strength=1, clip_denoised=False, alpha=0.5,
                     max_batch: int | None = None):
    """Drop-in for `Calid.upsample`, grouped rather than looped.

    Args:
        sa: (1, C, S, ...) -- trailing dims are (H, W) for the 2D model and
            (T, H, W) for the 3D one.
        max_batch: cap on items per model call; None means one call per level.

    Returns:
        (1, C, (S-1) * 2^scale + 1, ...)
    """
    for _ in range(scale):
        S = sa.shape[2]
        stack = sa[0].movedim(0, 1).contiguous()          # (S, C, ...)

        x, xt = _encode_and_invert(model, sampler, stack, device, steps,
                                   strength, clip_denoised, max_batch)

        gen = []
        for sl in _chunks(S - 1, max_batch):
            lo, hi = sl.start, sl.stop
            b = hi - lo
            xt_mid = interpolator(x0_1=x[lo:hi], x0_2=x[lo + 1:hi + 1],
                                  xt_1=xt[lo:hi], xt_2=xt[lo + 1:hi + 1],
                                  alpha=alpha)
            cond = model.prepare_condition(
                dict(current=None, prev=stack[lo:hi], next=stack[lo + 1:hi + 1],
                     text_embed=[''] * b),
                mode=model.mode)
            model.control_scales = [1.0] * 13
            pred = sampler.ddim_sample(
                model, device, steps=steps, batch_size=b,
                x_size=xt_mid.shape[1:], cond=cond, uncond=None, cfg_scale=1.0,
                cond_fn=None, x_T=xt_mid, clip_denoised=clip_denoised,
                strength=strength)['out']
            gen.append(model.vae_decode(pred))
        gen = torch.cat(gen, 0)                           # (S-1, C, ...)

        merged = torch.empty((2 * S - 1, *stack.shape[1:]),
                             dtype=stack.dtype, device=stack.device)
        merged[0::2] = stack
        merged[1::2] = gen
        sa = merged.movedim(0, 1)[None].clamp(-1, 1)      # (1, C, 2S-1, ...)
    return sa


@torch.no_grad()
def verify_matches_reference(model, sampler, interpolator, sa, device,
                             steps=8, alpha=0.5, tol=2e-2):
    """Check the batched path reproduces `Calid.upsample` on the same input.

    DDIM is deterministic, so the two differ only by floating-point
    associativity in the batched matmuls. `tol` is on mean absolute difference
    over a [-1, 1] volume.
    """
    ref = model.upsample(sa, sampler, interpolator, device, scale=1,
                         steps=steps, alpha=alpha, clip_denoised=False)
    got = batched_upsample(model, sampler, interpolator, sa, device, scale=1,
                           steps=steps, alpha=alpha, clip_denoised=False)
    if ref.shape != got.shape:
        return False, float('inf'), (tuple(ref.shape), tuple(got.shape))
    mad = float((ref - got).abs().mean())
    return mad <= tol, mad, tuple(ref.shape)
