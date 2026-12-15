"""
Image conditioning (Sec. 3.4) and Plucker ray coordinates.

"The input images I are processed by a frozen DINOv2-Base encoder, producing
patch tokens of dimension 768. These are concatenated along the channel
dimension with positional embeddings (32 channels), downsampled RGB values
(3 channels), and Plucker ray coordinates (6 channels) of each view. The image
tokens are projected to the hidden dimension of 1024 via a linear layer."

768 + 32 + 3 + 6 = 809 channels per image token.

DINOv2 says *what* was seen; it carries no information about *where in space*.
Since FRG's Gaussians live in free 3D space anchored to no grid, the model has
to infer position from image evidence alone -- Plucker rays are the bridge that
tells each token which line in world space it observed along.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Plucker rays
# --------------------------------------------------------------------------- #

def plucker_rays(K: torch.Tensor, c2w: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Per-pixel Plucker coordinates.

    A directed line is encoded as (d, m) with d the unit direction and
    m = o x d the moment. The moment does not depend on *which* point o of the
    ray you pick, so the 6-vector identifies the line itself rather than an
    arbitrary parameterisation of it -- unlike a naive (origin, direction) pair.

    Args:
        K:   (B, V, 3, 3) camera intrinsics, pixel units.
        c2w: (B, V, 4, 4) camera-to-world.

    Returns:
        (B, V, 6, H, W)
    """
    B, V = K.shape[:2]
    device, dtype = K.device, K.dtype

    ys, xs = torch.meshgrid(
        torch.arange(height, device=device, dtype=dtype) + 0.5,
        torch.arange(width, device=device, dtype=dtype) + 0.5, indexing='ij')
    pix = torch.stack([xs, ys, torch.ones_like(xs)], dim=-1)      # (H, W, 3)

    Kinv = torch.linalg.inv(K)                                    # (B, V, 3, 3)
    dirs_cam = torch.einsum('bvij,hwj->bvhwi', Kinv, pix)         # (B, V, H, W, 3)

    R = c2w[..., :3, :3]                                          # (B, V, 3, 3)
    o = c2w[..., :3, 3]                                           # (B, V, 3)
    d = torch.einsum('bvij,bvhwj->bvhwi', R, dirs_cam)
    d = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    m = torch.cross(o[:, :, None, None, :].expand_as(d), d, dim=-1)
    return torch.cat([d, m], dim=-1).permute(0, 1, 4, 2, 3).contiguous()


# --------------------------------------------------------------------------- #
# Positional embedding
# --------------------------------------------------------------------------- #

def sincos_2d(dim: int, h: int, w: int, device, dtype) -> torch.Tensor:
    """(dim, h, w) 2D sin-cos grid embedding. dim must be divisible by 4."""
    if dim % 4:
        raise ValueError('positional embedding dim must be divisible by 4')
    quarter = dim // 4
    omega = torch.exp(-math.log(10000.0)
                      * torch.arange(quarter, device=device, dtype=dtype) / quarter)
    ys = torch.arange(h, device=device, dtype=dtype)[:, None] * omega[None]
    xs = torch.arange(w, device=device, dtype=dtype)[:, None] * omega[None]
    ey = torch.cat([ys.sin(), ys.cos()], dim=-1)                  # (h, dim/2)
    ex = torch.cat([xs.sin(), xs.cos()], dim=-1)                  # (w, dim/2)
    emb = torch.cat([ey[:, None].expand(h, w, dim // 2),
                     ex[None, :].expand(h, w, dim // 2)], dim=-1)
    return emb.permute(2, 0, 1).contiguous()


# --------------------------------------------------------------------------- #
# Encoder
# --------------------------------------------------------------------------- #

class ImageConditioner(nn.Module):
    """Views -> conditioning tokens at the transformer hidden width.

    DINOv2 is frozen (Sec. 3.4), so it is kept in eval mode and excluded from
    gradient flow.
    """

    def __init__(self, cfg, dino: nn.Module | None = None):
        super().__init__()
        self.cfg = cfg
        self.dino = dino
        self._patch = 14                       # DINOv2 ViT patch size
        self.proj = nn.Linear(cfg.image_token_dim, cfg.hidden_dim)

    # ------------------------------------------------------------ backbone --
    @classmethod
    def with_dino(cls, cfg):
        """Load the frozen DINOv2-Base encoder (downloads on first use)."""
        from transformers import AutoModel
        dino = AutoModel.from_pretrained(cfg.dino_model)
        dino.eval()
        for p in dino.parameters():
            p.requires_grad_(False)
        return cls(cfg, dino=dino)

    @torch.no_grad()
    def _dino_tokens(self, images: torch.Tensor) -> torch.Tensor:
        """(N, 3, H, W) -> (N, D, h, w) patch tokens, class token dropped."""
        if self.dino is None:
            raise RuntimeError(
                'no DINOv2 backbone: build with ImageConditioner.with_dino(cfg), '
                'or pass precomputed features to forward(dino_features=...)')
        out = self.dino(pixel_values=images).last_hidden_state[:, 1:]   # drop CLS
        n, l, d = out.shape
        side = int(math.isqrt(l))
        return out.transpose(1, 2).reshape(n, d, side, side)

    # ------------------------------------------------------------- forward --
    def forward(self, images: torch.Tensor, K: torch.Tensor, c2w: torch.Tensor,
                dino_features: torch.Tensor | None = None) -> torch.Tensor:
        """Build image tokens.

        Args:
            images: (B, V, 3, H, W) in DINOv2's normalised range.
            K:      (B, V, 3, 3) intrinsics in pixels.
            c2w:    (B, V, 4, 4) camera-to-world.
            dino_features: optional (B, V, D, h, w), to skip the backbone.

        Returns:
            (B, V * h * w, hidden_dim)
        """
        B, V, _, H, W = images.shape
        flat = images.reshape(B * V, 3, H, W)

        if dino_features is None:
            feats = self._dino_tokens(flat)                       # (B*V, D, h, w)
        else:
            feats = dino_features.reshape(B * V, *dino_features.shape[2:])
        _, D, h, w = feats.shape

        rgb = F.adaptive_avg_pool2d(flat, (h, w))                 # (B*V, 3, h, w)

        pl = plucker_rays(K, c2w, H, W).reshape(B * V, 6, H, W)
        pl = F.adaptive_avg_pool2d(pl, (h, w))                    # (B*V, 6, h, w)

        pos = sincos_2d(self.cfg.pos_embed_dim, h, w, feats.device, feats.dtype)
        pos = pos[None].expand(B * V, -1, -1, -1)

        tok = torch.cat([feats, pos, rgb, pl], dim=1)             # (B*V, 809, h, w)
        tok = tok.flatten(2).transpose(1, 2)                      # (B*V, h*w, 809)
        tok = self.proj(tok)
        return tok.reshape(B, V * h * w, self.cfg.hidden_dim)
