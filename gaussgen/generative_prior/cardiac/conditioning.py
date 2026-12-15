"""
Slice-based conditioning, replacing the paper's camera model.

FRG conditions on posed perspective views: frozen DINOv2 features, plus Plucker
ray coordinates telling each token which line in world space it observed along.
Two things change for cardiac MR, and only these two:

1. **Geometry.** An MR slice is a parallel-projection sample of a *plane* with
   finite thickness, not a perspective ray. `data.slice_geometry` supplies
   position + normal + thickness in the cardiac frame (7 channels) where the
   paper uses Plucker (6).

2. **Appearance.** Slices are single-channel magnitude images, not RGB. DINOv2
   expects three channels and ImageNet statistics, so the slice is replicated
   across channels and standardised. That is a domain gap -- a natural-image
   encoder on cardiac MR -- but with 12 training subjects a frozen pretrained
   encoder is far safer than learning one, and it keeps the paper's structure.
   `encoder='conv'` swaps in a small trainable CNN for comparison, and
   `encoder='patchify'` the ViT stem -- non-overlapping patches through one
   linear map, no pretraining at all, everything left to the transformer.

Channel budget mirrors the paper closely: 768 (DINOv2) + 32 (positional) +
1 (intensity) + 7 (geometry) = 808, against the paper's 809. The patchify
stem reaches the same width differently: it absorbs intensity and geometry
*into* the patch, so its tokens are 768 (stem) + 32 (positional) = 800.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..model.conditioning import sincos_2d

# ImageNet statistics, since DINOv2 was trained with them.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

GEOMETRY_CHANNELS = 7
INTENSITY_CHANNELS = 1


class SmallConvEncoder(nn.Module):
    """Trainable fallback when DINOv2 is unavailable or undesirable."""

    def __init__(self, out_dim: int = 768, patch: int = 16):
        super().__init__()
        self.patch = patch
        ch = [1, 32, 64, 128, out_dim]
        layers = []
        for a, b in zip(ch[:-1], ch[1:]):
            layers += [nn.Conv2d(a, b, 3, stride=2, padding=1), nn.GroupNorm(8, b),
                       nn.SiLU()]
        self.net = nn.Sequential(*layers)

    def forward(self, x):                       # (N, 1, H, W) -> (N, D, h, w)
        return self.net(x)


class PatchifyEncoder(nn.Module):
    """The ViT stem: non-overlapping patches through one linear map.

    Deliberately the least opinionated encoder available -- no pretraining, no
    convolutional prior, no hierarchy. If it matches DINOv2 then the frozen
    natural-image features were not earning their place, which is the whole
    point of running it.

    It differs from the other encoders in one way that matters. DINOv2 and the
    conv stem see intensity only, and the geometry channels are
    `adaptive_avg_pool2d`'d onto the token grid afterwards -- so a token learns
    where its patch sits *on average* and the within-patch variation is thrown
    away. Here the geometry rides along inside the patch, and the linear map
    sees where every pixel of it sits in the cardiac frame.

    The LayerNorm is not decoration. Intensity is in [0, 1] while the cardiac
    positions run to roughly +/-1.5 and the normals to +/-1, so at
    initialisation the projection is dominated by whichever channel happens to
    have the largest scale -- which is not the one carrying the anatomy.
    """

    def __init__(self, in_ch: int, out_dim: int = 768, patch: int = 8):
        super().__init__()
        self.patch = patch
        self.in_ch = in_ch
        # A stride-p, kernel-p convolution *is* patchify followed by a single
        # linear map -- identical weights to unfold + nn.Linear, just without
        # materialising the unfolded copy.
        self.proj = nn.Conv2d(in_ch, out_dim, patch, stride=patch)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x):                       # (N, in_ch, H, W) -> (N, D, h, w)
        z = self.proj(x)
        return self.norm(z.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class SliceConditioner(nn.Module):
    """SAX slices + slice geometry -> transformer conditioning tokens."""

    def __init__(self, cfg, encoder: str = 'dino', dino=None,
                 pos_embed_dim: int = 32, coord_dim: int = GEOMETRY_CHANNELS,
                 use_intensity: bool = True, patch_size: int = 8, patch_dim: int = 768):
        """
        Args:
            coord_dim: geometry channels appended per token. 7 = the cardiac
                encoding (position, normal, thickness), 6 = Plucker, 0 = none.
                Selected by the `--coord`/`--channels` blocks.
            use_intensity: whether the raw downsampled intensity is appended
                alongside the encoder features. Ignored by `patchify`, which
                takes the intensity as its input rather than beside it.
            patch_size, patch_dim: `patchify` only -- the side of a patch in
                pixels and the width the linear map produces.
        """
        super().__init__()
        self.cfg = cfg
        self.encoder_kind = encoder
        self.pos_embed_dim = pos_embed_dim
        self.coord_dim = coord_dim
        self.use_intensity = use_intensity
        # True when the encoder consumes the intensity and geometry channels
        # itself, so the forward pass must not also concatenate them.
        self.absorbs_channels = False

        if encoder in ('dino', 'dinov2'):
            self.backbone = dino
            self.feat_dim = cfg.dino_dim
            self.encoder_kind = 'dino'
        elif encoder == 'conv':
            self.backbone = SmallConvEncoder(out_dim=256)
            self.feat_dim = 256
        elif encoder == 'patchify':
            # Intensity is the stem's *input*, not an extra channel beside it,
            # so `use_intensity` has nothing left to switch and the image-only
            # ablation would otherwise ask for a zero-channel stem.
            self.patch = patch_size
            self.stem_in = INTENSITY_CHANNELS + coord_dim
            self.backbone = PatchifyEncoder(self.stem_in, out_dim=patch_dim,
                                            patch=patch_size)
            self.feat_dim = patch_dim
            self.absorbs_channels = True
        else:
            raise ValueError(f'unknown encoder {encoder!r}')

        extra = (0 if self.absorbs_channels else
                 (INTENSITY_CHANNELS if use_intensity else 0) + coord_dim)
        in_dim = self.feat_dim + pos_embed_dim + extra
        self.token_dim = in_dim
        self.proj = nn.Linear(in_dim, cfg.hidden_dim)

    # ---------------------------------------------------------- backbones --
    @classmethod
    def with_dino(cls, cfg, **kw):
        from transformers import AutoModel
        dino = AutoModel.from_pretrained(cfg.dino_model)
        dino.eval()
        for p in dino.parameters():
            p.requires_grad_(False)
        return cls(cfg, encoder='dino', dino=dino, **kw)

    def encode_stack(self, slices: torch.Tensor) -> torch.Tensor:
        """(B, V, 1, H, W) -> (B, V, D, h, w). Every backbone sees each slice
        independently, so the slices are flattened into the batch."""
        B, V = slices.shape[:2]
        f = self._features(slices.reshape(B * V, *slices.shape[2:]))
        return f.reshape(B, V, *f.shape[1:])

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        """(N, 1, H, W) -> (N, D, h, w)."""
        if self.encoder_kind == 'conv':
            return self.backbone(x)

        # DINOv2 wants 3 channels with ImageNet statistics.
        rgb = x.repeat(1, 3, 1, 1)
        mean = torch.tensor(IMAGENET_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
        rgb = (rgb - mean) / std
        with torch.no_grad():
            out = self.backbone(pixel_values=rgb).last_hidden_state[:, 1:]  # drop CLS
        n, l, d = out.shape
        side = int(math.isqrt(l))
        return out.transpose(1, 2).reshape(n, d, side, side)

    # ------------------------------------------------------------ forward --
    def forward(self, slices: torch.Tensor, geometry: torch.Tensor,
                features: torch.Tensor | None = None) -> torch.Tensor:
        """
        Args:
            slices:   (B, V, 1, H, W) intensities in [0, 1].
            geometry: (B, V, 7, H, W) position / normal / thickness in the
                      cardiac frame.
            features: optional (B, V, D, h, w) precomputed backbone features,
                      which skips the frozen encoder entirely.

        Returns:
            (B, V * h * w, hidden_dim)
        """
        B, V, _, H, W = slices.shape
        flat = slices.reshape(B * V, 1, H, W)
        if self.absorbs_channels:
            # Geometry goes *through* the stem, at full pixel resolution. A
            # cached-feature path would be meaningless here: the stem is
            # trainable, so its outputs change every step.
            x = flat
            if self.coord_dim:
                x = torch.cat([flat, geometry.reshape(
                    B * V, geometry.shape[2], H, W)[:, :self.coord_dim]], dim=1)
            feats = self.backbone(x)
        elif features is None:
            feats = self.encode_stack(slices)
        else:
            feats = features
        if not self.absorbs_channels:
            feats = feats.reshape(B * V, *feats.shape[2:])
        _, _, h, w = feats.shape

        pos = sincos_2d(self.pos_embed_dim, h, w, feats.device, feats.dtype)
        pos = pos[None].expand(B * V, -1, -1, -1)
        parts = [feats, pos]
        if not self.absorbs_channels:
            if self.use_intensity:
                parts.append(F.adaptive_avg_pool2d(flat, (h, w)))
            if self.coord_dim:
                parts.append(F.adaptive_avg_pool2d(
                    geometry.reshape(B * V, geometry.shape[2], H, W)[:, :self.coord_dim],
                    (h, w)))

        tok = torch.cat(parts, dim=1)
        tok = tok.flatten(2).transpose(1, 2)
        out = self.proj(tok).reshape(B, V * h * w, self.cfg.hidden_dim)
        if getattr(self.cfg, 'rope', False):
            # 3D RoPE (ablation d): append each token's patch centre in the
            # cardiac frame -- the mean position of its pixels -- as three
            # trailing channels, split off again by the denoiser. Carried on
            # the token tensor so every caller passes it through unchanged.
            if geometry.shape[2] < 3:
                raise ValueError('rope needs the slice geometry (position channels); '
                                 'it is unavailable with --coord none')
            pos = F.adaptive_avg_pool2d(
                geometry.reshape(B * V, geometry.shape[2], H, W)[:, :3].float(), (h, w))
            pos = pos.flatten(2).transpose(1, 2).reshape(B, V * h * w, 3)
            out = torch.cat([out, pos.to(out.dtype)], dim=-1)
        return out
