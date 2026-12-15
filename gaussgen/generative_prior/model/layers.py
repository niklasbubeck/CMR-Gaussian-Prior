"""
Transformer building blocks for the FRG denoiser (Sec. 3.4).

"Each block consists of self-attention with 16 64-dimensional heads, AdaLN
conditioning on the timestep t, and a GEGLU feed-forward network. [...]
QK-normalization via RMSNorm is applied for training stability."
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rope import apply_rope


class RMSNorm(nn.Module):
    """Root-mean-square layer norm (Zhang & Sennrich 2019)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


class Attention(nn.Module):
    """Multi-head self-attention with optional QK-normalisation.

    QK-norm applies RMSNorm to the query and key *per head* before the dot
    product. It bounds the attention logits, which is what stops the scale blowup
    that otherwise destabilises deep DiTs.
    """

    def __init__(self, dim: int, n_heads: int, head_dim: int, qk_norm: bool = True):
        super().__init__()
        self.n_heads, self.head_dim = n_heads, head_dim
        inner = n_heads * head_dim
        self.qkv = nn.Linear(dim, inner * 3, bias=False)
        self.proj = nn.Linear(inner, dim)
        self.q_norm = RMSNorm(head_dim) if qk_norm else nn.Identity()
        self.k_norm = RMSNorm(head_dim) if qk_norm else nn.Identity()

    def forward(self, x, attn_mask=None, rope=None):
        B, L, _ = x.shape
        qkv = self.qkv(x).view(B, L, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)                       # (B, L, H, Dh)
        q, k = self.q_norm(q), self.k_norm(k)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))  # (B, H, L, Dh)
        if rope is not None:                              # after QK-norm, as usual
            q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        # attn_mask is a boolean key-padding mask broadcastable to (B,H,Lq,Lk);
        # True = attend. Used to hide padded conditioning tokens when the slice
        # count varies across the batch.
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.proj(out.transpose(1, 2).reshape(B, L, -1))


class GEGLU(nn.Module):
    """Gated feed-forward: GELU(xW) * xV, then project back."""

    def __init__(self, dim: int, mult: float = 4.0):
        super().__init__()
        hidden = int(dim * mult)
        self.w = nn.Linear(dim, hidden * 2)
        self.proj = nn.Linear(hidden, dim)

    def forward(self, x):
        a, b = self.w(x).chunk(2, dim=-1)
        return self.proj(F.gelu(a) * b)


class TimestepEmbedding(nn.Module):
    """Sinusoidal embedding of the flow-matching time, then an MLP."""

    def __init__(self, dim: int, freq_dim: int = 256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(),
                                 nn.Linear(dim, dim))

    def forward(self, t):
        half = self.freq_dim // 2
        freqs = torch.exp(-math.log(10000.0)
                          * torch.arange(half, device=t.device, dtype=torch.float32) / half)
        ang = t.float()[:, None] * freqs[None] * 1000.0
        return self.mlp(torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1))


class DiTBlock(nn.Module):
    """One DiT block: AdaLN-modulated attention + GEGLU FFN.

    AdaLN (Peebles & Xie) predicts per-channel scale, shift and a residual gate
    from the timestep embedding, so the network's behaviour varies smoothly with
    how far along the probability path it is.
    """

    def __init__(self, dim: int, n_heads: int, head_dim: int,
                 ffn_mult: float = 4.0, qk_norm: bool = True):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(dim, n_heads, head_dim, qk_norm=qk_norm)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.ffn = GEGLU(dim, ffn_mult)
        # 6 = (shift, scale, gate) for each of attention and FFN.
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)      # start as identity

    def forward(self, x, temb, attn_mask=None, rope=None):
        sh1, sc1, g1, sh2, sc2, g2 = self.ada(temb).chunk(6, dim=-1)
        mod = lambda h, s, b: h * (1 + s[:, None]) + b[:, None]
        x = x + g1[:, None] * self.attn(mod(self.norm1(x), sc1, sh1), attn_mask, rope)
        x = x + g2[:, None] * self.ffn(mod(self.norm2(x), sc2, sh2))
        return x


class FinalLayer(nn.Module):
    """AdaLN-modulated projection back to the token's input width."""

    def __init__(self, dim: int, out_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.proj = nn.Linear(dim, out_dim)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        for m in (self.ada[1], self.proj):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, x, temb):
        shift, scale = self.ada(temb).chunk(2, dim=-1)
        return self.proj(self.norm(x) * (1 + scale[:, None]) + shift[:, None])
