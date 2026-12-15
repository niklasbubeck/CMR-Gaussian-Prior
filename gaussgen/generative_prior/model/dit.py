"""
The FRG denoising transformer (Sec. 3.4, Fig. 3).

"The image tokens are projected to the hidden dimension of 1024 via a linear
layer, and concatenated with the patchified noisy Gaussian tokens and 32
learnable embedding tokens acting as registers. The combined sequence is
processed by 18 transformer blocks. [...] The transformer output is mapped to
the input size via a linear projection."

Note what does and does not get positional information. Image tokens carry
Plucker rays and a 2D positional embedding, because pixel (i, j) of view v is a
specific ray -- that structure is real. Gaussian tokens carry **no positional
encoding at all**: their storage order is arbitrary, so asserting an order would
be a false claim. Sec. 3.2 is explicit that the DiT "operates on Gaussian tokens
without positional encodings, and is agnostic to sequence length and order, so a
trained model can be fine-tuned on different numbers of Gaussians."

The model predicts the *clean* sample (x-prediction), not the velocity:
"The model f_theta predicts the clean sample directly (x-prediction), yielding
zhat_1 = f_theta(z_t, t, I), from which the velocity field
v_t = (zhat_1 - z_t)/(1 - t) is derived."
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .config import FRGConfig
from .layers import DiTBlock, FinalLayer, TimestepEmbedding
from .rope import rope_omega, rope_tables
from .tokens import patchify, unpatchify


class FRGDenoiser(nn.Module):
    """Predicts the clean Gaussian set from a noisy one plus image conditioning."""

    def __init__(self, cfg: FRGConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.hidden_dim

        # Patchified Gaussian tokens -> hidden width. Input width is
        # patch_size * C, doubled when the rendering gradient is concatenated.
        self.gauss_in = nn.Linear(cfg.gaussian_token_dim, d)

        # Sec. 3.4: 32 learnable tokens acting as registers (Darcet et al.).
        # They give attention somewhere to park global information instead of
        # hijacking content tokens for it.
        self.registers = nn.Parameter(torch.randn(1, cfg.n_registers, d) * 0.02)

        self.t_embed = TimestepEmbedding(d)
        self.blocks = nn.ModuleList([
            DiTBlock(d, cfg.n_heads, cfg.head_dim, cfg.ffn_mult, cfg.qk_norm)
            for _ in range(cfg.n_blocks)
        ])
        # Output width is the *clean* Gaussian token: patch_size * C, with no
        # gradient channels (those are an input-side conditioning signal only).
        self.final = FinalLayer(d, cfg.patch_size * cfg.c_gaussian)

        if getattr(cfg, 'rope', False):
            if not 0 < cfg.rope_dims <= cfg.head_dim:
                raise ValueError(f'rope_dims {cfg.rope_dims} must be in (0, head_dim={cfg.head_dim}]')
            self.register_buffer('rope_omega', rope_omega(
                cfg.rope_dims, cfg.rope_min_wavelength_mm, cfg.rope_max_wavelength_mm))
            # Normalisation of the position channels, to recover cardiac-frame
            # means from z_t. Filled by `set_position_stats`, saved with the
            # weights; std 0 marks "never set" and is refused in forward.
            self.register_buffer('pos_mean', torch.zeros(3))
            self.register_buffer('pos_std', torch.zeros(3))

        r = float(getattr(cfg, 'tread_ratio', 0.0))
        if r > 0:
            s0, s1 = int(cfg.tread_start), int(cfg.tread_end)
            if not (0 <= s0 <= s1 < cfg.n_blocks):
                raise ValueError(
                    f'TREAD route blocks {s0}..{s1} must satisfy '
                    f'0 <= start <= end < n_blocks={cfg.n_blocks}')
            if not 0 < r < 1:
                raise ValueError(f'tread_ratio must be in (0, 1), got {r}')
            if cfg.tread_tokens not in ('gauss', 'all'):
                raise ValueError(f"tread_tokens must be 'gauss' or 'all'")

    def set_position_stats(self, mean, std):
        """Per-channel mean/std of the first three (position) channels."""
        self.pos_mean.copy_(torch.as_tensor(mean, dtype=torch.float32)[:3])
        self.pos_std.copy_(torch.as_tensor(std, dtype=torch.float32)[:3])

    def _rope(self, z_t, t, img_pos, n_gauss, B):
        """cos/sin tables over the full sequence [gauss | registers | image]."""
        cfg = self.cfg
        # Eager-only guard: a data-dependent branch would break the compiled
        # graph (and force a GPU sync) on every forward.
        if not torch.compiler.is_compiling() and not bool((self.pos_std > 0).all()):
            raise RuntimeError('rope is on but set_position_stats() was never called')
        p = cfg.patch_size
        gpos = z_t[..., :3].float() * self.pos_std + self.pos_mean        # (B, N, 3)
        gpos = gpos.view(B, n_gauss, p, 3).mean(2)                         # per token
        parts = [gpos, gpos.new_zeros(B, cfg.n_registers, 3)]
        if img_pos is not None:
            parts.append(img_pos.float())
        pos_mm = torch.cat(parts, 1) * cfg.rope_length_scale_mm
        scale = t.float() if cfg.rope_t_scale else torch.ones_like(t, dtype=torch.float32)
        return rope_tables(pos_mm, scale, self.rope_omega)

    # --------------------------------------------------------------------- #
    def forward(self, z_t: torch.Tensor, t: torch.Tensor,
                image_tokens: torch.Tensor | None,
                render_grad: torch.Tensor | None = None,
                token_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Predict the clean Gaussian set.

        Args:
            z_t:          (B, N, C) noisy Gaussians at time t, normalised.
            t:            (B,) in [0, 1].
            image_tokens: (B, L_img, d) from `ImageConditioner`, or None for the
                          unconditional branch used by classifier-free guidance.
                          With `cfg.rope`: (B, L_img, d + 3), the last three
                          channels being each token's cardiac-frame position.
            render_grad:  (B, N, C) gradient of the photometric loss w.r.t. the
                          Gaussian parameters, concatenated as extra channels
                          (Sec. 3.3). Required when `cfg.concat_render_grad`.

        Returns:
            zhat_1: (B, N, C) predicted clean sample.
        """
        B, N, C = z_t.shape
        if C != self.cfg.c_gaussian:
            raise ValueError(f'expected {self.cfg.c_gaussian} channels, got {C}')

        x = z_t
        if self.cfg.concat_render_grad:
            if render_grad is None:
                render_grad = torch.zeros_like(z_t)
            x = torch.cat([x, render_grad], dim=-1)

        tokens = self.gauss_in(patchify(x, self.cfg.patch_size))   # (B, N/p, d)
        n_gauss = tokens.shape[1]

        rope = None
        if getattr(self.cfg, 'rope', False):
            img_pos = None
            if image_tokens is not None:
                image_tokens, img_pos = image_tokens[..., :-3], image_tokens[..., -3:]
            rope = self._rope(z_t, t, img_pos, n_gauss, B)

        seq = [tokens, self.registers.expand(B, -1, -1)]
        if image_tokens is not None:
            seq.append(image_tokens)
        h = torch.cat(seq, dim=1)

        # When the conditioning slice count varies across the batch, padded
        # image tokens are marked invalid in `token_mask` (B, L_img) and must
        # not be attended to. Gauss tokens and registers are always valid; the
        # key-padding mask (B,1,1,L) hides only the padded image keys. Padded
        # tokens as *queries* are harmless -- their outputs are discarded.
        attn_mask = None
        if token_mask is not None and image_tokens is not None:
            n_fixed = tokens.shape[1] + self.registers.shape[1]
            valid = torch.cat([
                torch.ones(B, n_fixed, dtype=torch.bool, device=h.device),
                token_mask.to(h.device, torch.bool)], dim=1)
            attn_mask = valid[:, None, None, :]            # (B,1,1,L) key mask

        temb = self.t_embed(t)
        cfg = self.cfg
        route = self.training and float(getattr(cfg, 'tread_ratio', 0.0)) > 0
        fp32_next = False
        for i, blk in enumerate(self.blocks):
            if route and i == cfg.tread_start:
                h_full, mask_full = h, attn_mask
                keep = self._tread_keep(B, n_gauss, h.shape[1], h.device)
                h = h.gather(1, keep[..., None].expand(-1, -1, h.shape[-1]))
                rope_full = rope
                if rope is not None:          # positions travel with the tokens
                    idx = keep[:, None, :, None].expand(-1, 1, -1, rope[0].shape[-1])
                    rope = tuple(r.gather(2, idx) for r in rope)
                if attn_mask is not None:
                    attn_mask = attn_mask.gather(
                        3, keep[:, None, None, :].expand(-1, 1, 1, -1))
            if fp32_next:
                with torch.autocast('cuda', enabled=False):
                    h = blk(h.float(), temb.float(), attn_mask, rope)
                fp32_next = False
            else:
                h = blk(h, temb, attn_mask, rope)
            if route and i == cfg.tread_end:
                # Out-of-place scatter: h_full is the pre-route state, so the
                # routed tokens come back exactly as they left -- TREAD's
                # "transport". Order is restored, so h[:, :n_gauss] below is
                # still the Gaussian block.
                h = h_full.scatter(
                    1, keep[..., None].expand(-1, -1, h.shape[-1]),
                    h.to(h_full.dtype))
                attn_mask = mask_full
                rope = rope_full
                fp32_next = bool(getattr(cfg, 'tread_fp32_after', True))

        out = self.final(h[:, :n_gauss], temb)                     # (B, N/p, p*C)
        return unpatchify(out, self.cfg.patch_size)

    # --------------------------------------------------------------------- #
    def _tread_keep(self, B: int, n_gauss: int, L: int, device) -> torch.Tensor:
        """Sequence positions that go *through* the routed blocks, (B, L_keep).

        Registers are always kept: there are only a few, they are where global
        information is parked, and routing them would starve exactly the
        blocks that use them. Of the routable positions, `int(M * ratio)` are
        routed past -- the reference's `num_mask = int(N * selection_rate)` --
        chosen independently per sample. The count is fixed, so every tensor
        shape is static and torch.compile does not recompile per batch.
        """
        R = self.registers.shape[1]
        reg = torch.arange(n_gauss, n_gauss + R, device=device)
        if self.cfg.tread_tokens == 'all':
            routable = torch.cat([torch.arange(n_gauss, device=device),
                                  torch.arange(n_gauss + R, L, device=device)])
            fixed = reg
        else:
            routable = torch.arange(n_gauss, device=device)
            fixed = torch.cat([reg, torch.arange(n_gauss + R, L, device=device)])
        M = routable.numel()
        n_keep = M - int(M * self.cfg.tread_ratio)
        pick = torch.rand(B, M, device=device).argsort(dim=1)[:, :n_keep]
        return torch.cat([routable[pick], fixed.expand(B, -1)], dim=1)

    # --------------------------------------------------------------------- #
    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
