"""
Every hyperparameter from Free-Range Gaussians (arXiv:2604.04874v1), with the
section it comes from.

Values marked INFERRED are not stated in the paper; the reasoning is given
inline. Everything else is quoted directly.
"""

from __future__ import annotations

from dataclasses import dataclass

# Sec. 3.1: "the standard parameterization of 3D Gaussians by mean position,
# log-scale, quaternion rotation, logit-opacity, and RGB color."  Sec. 3.2
# states C = 14, which is exactly 3 + 3 + 4 + 1 + 3.
C_GAUSSIAN = 14
SLICES = {
    'mean': slice(0, 3),
    'log_scale': slice(3, 6),
    'quat': slice(6, 10),
    'logit_opacity': slice(10, 11),
    'rgb': slice(11, 14),
}
CHANNEL_NAMES = (
    'mean_x', 'mean_y', 'mean_z',
    'log_scale_x', 'log_scale_y', 'log_scale_z',
    'quat_w', 'quat_x', 'quat_y', 'quat_z',
    'logit_opacity',
    'rgb_r', 'rgb_g', 'rgb_b',
)


@dataclass
class FRGConfig:
    # Per-Gaussian channel count. The paper's value is 14 (Sec. 3.2); it is a
    # field rather than a constant only so that adaptations with a different
    # appearance block can reuse the core unchanged. Leave at 14 for the paper.
    c_gaussian: int = C_GAUSSIAN

    # ---------------------------------------------------------------- data --
    n_gaussians: int = 16384            # K, the size of every target set
    image_size: int = 512
    n_input_views: int = 4              # Sec. 4: "as few as four images"

    # ------------------------------------------------------------ backbone --
    # Sec. 3.4.
    hidden_dim: int = 1024
    n_blocks: int = 18
    n_heads: int = 16
    head_dim: int = 64                  # 16 x 64 = 1024
    n_registers: int = 32               # "32 learnable embedding tokens acting as registers"
    qk_norm: bool = True                # "QK-normalization via RMSNorm"
    ffn_mult: float = 4.0               # INFERRED: standard DiT ratio; not stated.

    # --------------------------------------------------------- conditioning --
    # Sec. 3.4: frozen DINOv2-Base, patch tokens of dim 768, concatenated along
    # the channel dimension with positional embeddings (32), downsampled RGB (3)
    # and Plucker ray coordinates (6).  768 + 32 + 3 + 6 = 809.
    dino_model: str = 'facebook/dinov2-base'
    dino_dim: int = 768
    pos_embed_dim: int = 32
    rgb_dim: int = 3
    plucker_dim: int = 6

    @property
    def image_token_dim(self) -> int:
        return self.dino_dim + self.pos_embed_dim + self.rgb_dim + self.plucker_dim

    # ------------------------------------------------------ patchification --
    # Sec. 3.2: "we group pairs of sibling Gaussians into single tokens, halving
    # the sequence from R^{N x C} to R^{(N/2) x 2C}". Not used by default: one
    # token per Gaussian, so the token set is a permutation of the Gaussian set
    # and RoPE sees each Gaussian's own position. >1 groups consecutive
    # Gaussians in storage order (model/tokens.py).
    patch_size: int = 1

    # Sec. 3.3: the gradient of the photometric loss w.r.t. the Gaussian
    # parameters is "concatenated to the noisy inputs as additional channels".
    # Applied during both training and inference.
    concat_render_grad: bool = True

    @property
    def gaussian_token_dim(self) -> int:
        per_gaussian = self.c_gaussian * (2 if self.concat_render_grad else 1)
        return per_gaussian * self.patch_size

    @property
    def n_gaussian_tokens(self) -> int:
        return self.n_gaussians // self.patch_size

    # ---------------------------------------------------------------- loss --
    # Sec. 3.3:  w(t) = 50 * (min(1, t/0.9))^5
    render_weight_scale: float = 50.0
    render_weight_knee: float = 0.9
    render_weight_power: float = 5.0

    # ------------------------------------------------------------ guidance --
    lambda_pg: float = 50.0             # Sec. 3.3: "we use lambda_PG = 50"
    cfg_dropout: float = 0.10           # Sec. 3.3: "with probability 10% during training"
    cfg_scale: float = 2.0              # Sec. 3.3 requires s > 1; value not stated. INFERRED.

    # ------------------------------------------------------------ training --
    # Sec. 3.5.
    lr: float = 1e-4
    lr_min: float = 5e-6                # "cosine decay to 5e-6"
    warmup_steps: int = 2_000
    total_steps: int = 700_000
    optimizer: str = 'adamw'
    # 'cosine' is the paper (Sec. 3.5: decay to 5e-6). 'constant' holds `lr`
    # flat after warmup -- useful when the loss is still falling at the end of
    # a run and a decaying schedule would be the thing stopping it.
    lr_schedule: str = 'cosine'
    weight_decay: float = 0.01          # INFERRED: AdamW default; not stated.
    timestep_schedule: str = 'cosine'   # "Timesteps t follow a cosine schedule [39]"
    # Logit-normal parameters, used when timestep_schedule == 'logit_normal'.
    # SD3's best setting is (0, 1). Not in the FRG paper.
    t_logit_mean: float = 0.0
    t_logit_std: float = 1.0
    # What the network emits. 'x' is the paper (clean sample, Sec. 3.3); 'v' is
    # the velocity z_1 - eps, the standard in SiT / SD3 / LightningDiT. Not a
    # model-shape change -- the same weights could in principle be read either
    # way -- but checkpoints are only meaningful under the type they were
    # trained with, so it is saved in the checkpoint's cfg and read back.
    prediction: str = 'x'
    # -------------------------------------------------------------- TREAD --
    # Token routing (Krause et al. 2025). During training a random fraction
    # `tread_ratio` of the routable tokens skips blocks
    # tread_start..tread_end (both inclusive, matching the reference
    # implementation's start_layer_idx / end_layer_idx) and is re-inserted
    # carrying its pre-route state. Inactive at eval, so inference is
    # unchanged. 0 disables. Reference default for a 12-block DiT-B/2:
    # ratio 0.5, blocks 2..8.
    tread_ratio: float = 0.0
    tread_start: int = 2
    tread_end: int = 8
    # 'gauss' routes only Gaussian tokens (the generated content, 80% of the
    # sequence at K=16384); 'all' also routes image tokens. Registers never.
    tread_tokens: str = 'gauss'
    # The reference runs the block after re-insertion with autocast disabled:
    # it sees a mix of stale (routed) and fresh tokens and is where bf16
    # instability would surface.
    tread_fp32_after: bool = True

    # ------------------------------------------------------- prior noise --
    # Not in the paper (flow/matching.py, prior_noise / couple_noise). 1.0 / 'independent' = the paper.
    noise_scale_xyz: float = 1.0        # prior std of the centre channels 0:3 (normalised units)
    noise_coupling: str = 'independent'  # 'independent' | 'ot_xyz' | 'ot_all' (training pairs only)
    # The prior of the centre channels (flow/matching.py prior_noise): the t = 0 end of the training pairs and the
    # sampler's start. 'statistics' = the data-driven soft box of the training centres (alone),
    # 'gaussian' = N(0, noise_scale_xyz^2) (the paper; every checkpoint written before 2026-11-23: a config without
    # the field reads as gaussian). New runs of train_cardiac.py default to 'gaussian' (--prior-xyz).
    prior_xyz: str = 'gaussian'
    prior_box_h: list | None = None     # soft box per axis, U(-h, h) + N(0, s^2), normalised units
    prior_box_s: list | None = None

    # ---------------------------------------------------------- 3D RoPE --
    # Ablation d (model/rope.py). Off = the paper's position-free DiT. When on,
    # the conditioner appends each image token's 3D position as 3 trailing
    # channels and the denoiser splits them off; Gaussian-token positions come
    # from the noisy means via `pos_mean`/`pos_std` buffers.
    rope: bool = False
    rope_dims: int = 48                 # rotated channels per head (of head_dim)
    rope_min_wavelength_mm: float = 5.0
    rope_max_wavelength_mm: float = 300.0
    rope_length_scale_mm: float = 60.0  # cardiac-frame unit -> mm
    rope_t_scale: bool = True           # angle * t: inert at pure noise

    # ----------------------------------------------------------- inference --
    # Sec. 3.6: "we integrate the learned velocity field with 50 Euler steps
    # (dt = 0.02)".
    n_sampling_steps: int = 50
