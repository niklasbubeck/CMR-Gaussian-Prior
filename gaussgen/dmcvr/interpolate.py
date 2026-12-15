"""What DMCVR is used for: the slice between two given slices (`DMCVR.interpolate` of the CaLID repository), a
reconstruction of a slice through its own codes, and the densification of a stack by repeated bisection."""
from __future__ import annotations

import torch

from .sampler import ddim_invert, ddim_sample, slerp


def three(x):
    """(B, H, W) or (B, 1, H, W) in [-1, 1] -> (B, 3, H, W)."""
    x = x[:, None] if x.dim() == 3 else x
    return x.expand(-1, 3, -1, -1) if x.shape[1] == 1 else x


@torch.no_grad()
def reconstruct(model, x, steps: int = 20, clip: bool = True):
    """x encoded to (codes, noise) and decoded again; (B, H, W) in [-1, 1]."""
    x = three(x)
    cond = model.condition(x)
    return ddim_sample(model, ddim_invert(model, x, cond, steps, clip), cond, steps, clip).mean(1)


@torch.no_grad()
def interpolate(model, prev, nxt, alpha: float = 0.5, steps: int = 20, clip: bool = True):
    """The slice at fraction alpha between slices prev and nxt (each (B, H, W) or (B, 1 | 3, H, W) in [-1, 1]):
    both are inverted to their noise codes under their own condition; the noise is interpolated spherically, the
    style and segmentation codes linearly; the result is sampled with DDIM. Returns (B, H, W) (channel mean).

    The spherical angle is computed over the whole batch (as in the repository), so a batch of pairs is not exactly
    the same as the pairs one by one; `densify` therefore runs one pair at a time."""
    a, b = three(prev), three(nxt)
    ca, cb = model.condition(a), model.condition(b)
    xT = slerp(ddim_invert(model, a, ca, steps, clip), ddim_invert(model, b, cb, steps, clip), alpha)
    cond = {k: (1 - alpha) * ca[k] + alpha * cb[k] for k in ca}
    return ddim_sample(model, xT, cond, steps, clip).mean(1)


@torch.no_grad()
def densify(model, stack, k: int = 1, steps: int = 20, clip: bool = True):
    """A stack (S, H, W) in [-1, 1] after k bisections: (2^k (S - 1) + 1, H, W). Every given slice is kept; each pass
    inserts the midpoint between neighbours (generated slices of earlier passes are inputs of later ones, as in
    `DMCVR.upsample`)."""
    for _ in range(k):
        out = []
        for i in range(len(stack) - 1):
            out += [stack[i], interpolate(model, stack[i][None], stack[i + 1][None], 0.5, steps, clip)[0].clamp(-1, 1)]
        stack = torch.stack(out + [stack[-1]])
    return stack


@torch.no_grad()
def encode_stack(model, stack, steps: int = 20, clip: bool = True, batch: int = 16):
    """Codes of every slice of a stack (S, H, W) in [-1, 1]: dict(style, seg_style, noise), each with leading S."""
    x = three(stack)
    out = dict(style=[], seg_style=[], noise=[])
    for s in range(0, len(x), batch):
        c = model.condition(x[s:s + batch])
        out['style'].append(c['style']); out['seg_style'].append(c['seg_style'])
        out['noise'].append(ddim_invert(model, x[s:s + batch], c, steps, clip))
    return {k: torch.cat(v) for k, v in out.items()}


@torch.no_grad()
def between(model, codes: dict, targets, steps: int = 20, clip: bool = True, batch: int = 32):
    """Slices at `targets` = [(a, b, alpha), ...]: fraction alpha between slices a and b of the encoded stack `codes`
    (encode_stack). Each target interpolates its own pair (noise spherically, codes linearly), exactly as
    `interpolate` does for one pair; the DDIM sampling is batched. Returns (len(targets), H, W) in [-1, 1]."""
    xT, style, seg = [], [], []
    for a, b, al in targets:
        xT.append(slerp(codes['noise'][a:a + 1], codes['noise'][b:b + 1], al))
        style.append((1 - al) * codes['style'][a:a + 1] + al * codes['style'][b:b + 1])
        seg.append((1 - al) * codes['seg_style'][a:a + 1] + al * codes['seg_style'][b:b + 1])
    xT, style, seg = torch.cat(xT), torch.cat(style), torch.cat(seg)
    out = [ddim_sample(model, xT[s:s + batch], dict(style=style[s:s + batch], seg_style=seg[s:s + batch]), steps, clip).mean(1)
           for s in range(0, len(xT), batch)]
    return torch.cat(out).clamp(-1, 1)
