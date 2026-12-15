"""
Flow matching: probability path, losses and the Euler sampler (Sec. 3.1, 3.3, 3.6).

Path and prediction target
--------------------------
"we define a linear probability path between a standard normal prior N(0, I) and
the data distribution of 3D Gaussians. Then, given a ground-truth 3D Gaussian
z_1 and noise eps ~ N(0, I), the interpolated sample at time t in [0,1] is
z_t = (1 - t) eps + t z_1. The model f_theta predicts the clean sample directly
(x-prediction), yielding zhat_1 = f_theta(z_t, t, I), from which the velocity
field v_t = (zhat_1 - z_t)/(1 - t) is derived."

The true velocity of this path is dz_t/dt = z_1 - eps, which is what the flow
matching loss regresses against:

    L_FM = || (zhat_1 - z_t)/(1 - t)  -  (z_1 - eps) ||_2^2

**This is where the permutation problem disappears.** The target is defined
relative to the specific noise sample z_1 was paired with, so index i of the
noise, the interpolant and the target are the same index throughout. No two sets
are ever compared, so no Chamfer, EMD or Hungarian matching is needed:
"Correspondence is established by construction: each noisy training sample
interpolates between a specific ground-truth Gaussian and noise, with the
ordering kept fixed."

Rendering loss
--------------
"we weight the rendering losses R_Held and R_Seen, over held-out ground-truth
and observed input views, respectively, with a monotonically increasing function

    w(t) = 50 * (min(1, t/0.9))^5

that concentrates supervision on later stages, when the model's prediction is
close to z_1. The combined training loss is L = L_FM + w(t) * (R_Held + R_Seen)."

The rendering loss is permutation-invariant by construction -- it looks at the
image, and rendering sums over primitives -- so it complements the
order-dependent flow matching term.
"""

from __future__ import annotations

import math

import numpy as np

import torch


# --------------------------------------------------------------------------- #
# Timestep sampling
# --------------------------------------------------------------------------- #

def sample_timesteps(batch: int, device, schedule: str = 'cosine',
                     t_min: float = 1e-3, t_max: float = 0.99,
                     logit_mean: float = 0.0,
                     logit_std: float = 1.0) -> torch.Tensor:
    """Draw t in (t_min, t_max).

    Sec. 3.5 says only "Timesteps t follow a cosine schedule [39]", citing
    Nichol & Dhariwal. That reference defines a cosine *noise* schedule for
    DDPM, not a timestep sampling density for flow matching, so the exact
    mapping is not pinned down by the paper. We use the standard cosine warp

        t = 1 - cos(pi u / 2),  u ~ U(0, 1)

    which places most density near t = 0, where the interpolant is noisiest and
    the prediction hardest, and comparatively little near t = 1.

    `t_max` is a NUMERICAL NECESSITY not discussed in the paper. As shown in
    `flow_matching_loss`, L_FM carries a factor 1/(1-t)^2, so t = 0.9999 scales
    the loss by 1e8 and training diverges. Capping at 0.99 bounds the factor at
    1e4, which is survivable with the gradient clipping the trainer applies.
    Raising `t_max` toward 1 without other changes will blow up.
    """
    if schedule == 'logit_normal':
        # SD3 (Esser et al. 2024, eq. 19): t = sigmoid(n), n ~ N(m, s). With
        # m = 0 it is symmetric about t = 0.5, so the convention clash (SD3 puts
        # noise at t = 1, this codebase at t = 0) does not matter; a nonzero m
        # would have to be negated to mean the same thing. lognorm(0, 1) ranked
        # first across their ablation, and in LightningDiT it was the largest
        # single objective-side gain (-2.62 FID).
        n = torch.randn(batch, device=device) * logit_std + logit_mean
        return torch.sigmoid(n).clamp(t_min, t_max)
    u = torch.rand(batch, device=device)
    if schedule == 'uniform':
        t = u
    elif schedule == 'cosine':
        t = 1.0 - torch.cos(0.5 * math.pi * u)
    else:
        raise ValueError(f'unknown timestep schedule {schedule!r}')
    return t.clamp(t_min, t_max)


PREDICTIONS = ('x', 'v')


def timestep_bounds(cfg) -> tuple[float, float]:
    """Clamp range for training timesteps, which depends on the parameterisation.

    x-prediction needs t_max = 0.99: its loss carries 1/(1-t)^2 (see
    `flow_matching_loss`), so letting t approach 1 diverges. v-prediction has
    no such factor -- its loss is a plain MSE on the velocity -- so the whole
    interval is usable and the clamp only guards against sigmoid rounding to
    exactly 0 or 1 in fp32.
    """
    if getattr(cfg, 'prediction', 'x') == 'v':
        return 1e-5, 1.0 - 1e-5
    return 1e-3, 0.99


def sample_t(batch: int, device, cfg) -> torch.Tensor:
    """Timesteps for a training or validation batch, as configured by `cfg`.

    The single entry point the trainer should use: it reads the schedule, its
    logit-normal parameters and the prediction-dependent bounds together, so
    they cannot drift apart between the training loop and validation.
    """
    lo, hi = timestep_bounds(cfg)
    return sample_timesteps(batch, device, cfg.timestep_schedule, lo, hi,
                            getattr(cfg, 't_logit_mean', 0.0),
                            getattr(cfg, 't_logit_std', 1.0))


# --------------------------------------------------------------------------- #
# Path
# --------------------------------------------------------------------------- #

def model_to_velocity(out: torch.Tensor, z_t: torch.Tensor, t: torch.Tensor,
                      prediction: str = 'x') -> torch.Tensor:
    """Turn the network output into a velocity, whatever it was trained to emit.

    Everything that integrates the flow goes through here, which is what makes
    the sampler, the PSNR probe, the figures and guidance parameterisation-
    agnostic. Guidance blends model outputs linearly, and for a fixed t the map
    out -> v is affine in both cases, so blending before or after conversion
    gives the same velocity.
    """
    if prediction == 'v':
        return out
    if prediction == 'x':
        return velocity_from_x(out, z_t, t)
    raise ValueError(f'unknown prediction {prediction!r}; expected {PREDICTIONS}')


def model_to_x(out: torch.Tensor, z_t: torch.Tensor, t: torch.Tensor,
               prediction: str = 'x') -> torch.Tensor:
    """Turn the network output into a clean-sample estimate zhat_1.

    For v-prediction, z_t = (1-t) eps + t z_1 and v = z_1 - eps give
    z_1 = z_t + (1-t) v exactly.
    """
    if prediction == 'x':
        return out
    if prediction == 'v':
        tt = t.view(-1, *([1] * (z_t.dim() - 1)))
        return z_t + (1.0 - tt) * out
    raise ValueError(f'unknown prediction {prediction!r}; expected {PREDICTIONS}')



# --------------------------------------------------------------------------- #
# Prior noise and its pairing with the targets (not in the paper)
# --------------------------------------------------------------------------- #
# Two departures from eps ~ N(0, I) paired row-by-row, both off by default (cfg.noise_scale_xyz = 1,
# cfg.noise_coupling = 'independent' reproduce the paper):
#   noise_scale_xyz   the prior's standard deviation on the centre channels 0:3 (normalised units); < 1 starts the
#                     centres closer to the population mean. Changes the prior, so the sampler draws the same.
#   prior_xyz         'statistics': the centres' prior is the data-driven soft box alone (prior_noise);
#                     training pairs and the sampler's start alike.
#   noise_coupling    which noise row each Gaussian is paired with in training. 'ot_xyz' / 'ot_all' permute the
#                     rows of eps by an optimal assignment (squared centre distance in mm / squared distance over all
#                     normalised channels), so the paths are short while the noise SET, and therefore the sampler's
#                     starting distribution, is unchanged (equivariant / OT flow matching). Training only.
#                     Centre travel at K = 256, median 89 mm independent,
#                     21 mm ot_xyz, 47 mm ot_all.
NOISE_COUPLINGS = ('independent', 'ot_xyz', 'ot_all')


PRIOR_XYZ = ('statistics', 'gaussian')


def prior_noise(shape, cfg, device=None, generator=None, like: torch.Tensor | None = None) -> torch.Tensor:
    """A draw from the prior -- the t = 0 end of the training pairs AND the sampler's start. cfg.prior_xyz:

    gaussian     N(0, I), the centre channels N(0, noise_scale_xyz^2) (the paper at noise_scale_xyz = 1)
    statistics   the centre channels: a draw from the data-driven soft box of the training centres, U(-h, h) +
                 N(0, s^2) per axis (cfg.prior_box_h / prior_box_s: cardiac/soft_box.py, fitted by train_cardiac.py;
                 one (h, s) shared by x and y, one for z) -- the box alone, it has the data's own spread, so
                 noise_scale_xyz does not apply; the other channels N(0, 1)
    (normalised units: 0 = the population-mean centre, 1 = its std per axis)"""
    if like is not None:
        z = torch.randn(like.shape, device=like.device, dtype=like.dtype, generator=generator)
    else:
        z = torch.randn(shape, device=device, generator=generator)
    s = float(getattr(cfg, 'noise_scale_xyz', 1.0))
    if s != 1.0:
        z[..., :3] *= s
    mode = getattr(cfg, 'prior_xyz', 'gaussian') or 'gaussian'
    if mode not in PRIOR_XYZ:
        raise ValueError(f'unknown prior_xyz {mode!r}; expected {PRIOR_XYZ}')
    if mode == 'statistics':
        h, bs = getattr(cfg, 'prior_box_h', None), getattr(cfg, 'prior_box_s', None)
        if h is None or bs is None:
            raise ValueError("prior_xyz 'statistics' needs cfg.prior_box_h / prior_box_s (the soft box of the "
                             "training centres, fitted by train_cardiac.py)")
        h = torch.tensor([float(x) for x in h], device=z.device, dtype=z.dtype)
        bs = torch.tensor([float(x) for x in bs], device=z.device, dtype=z.dtype)
        u = torch.rand((*z.shape[:-1], 3), device=z.device, dtype=z.dtype, generator=generator)
        g = torch.randn((*z.shape[:-1], 3), device=z.device, dtype=z.dtype, generator=generator)
        z[..., :3] = (2 * u - 1) * h + g * bs
    return z


def sampler_start(shape, cfg, device=None, generator=None) -> torch.Tensor:
    """The sampler's state at t = 0: a draw from the prior (prior_noise), the same distribution training pairs with."""
    return prior_noise(shape, cfg, device=device, generator=generator)


# The assignments of couple_noise run in a pool of worker processes (scipy's solver is serial: ~0.1 s per subject at
# K = 1024), so a batch costs about one assignment instead of B of them. The trainer builds its batches in-process
# once the data are cached on the GPU, so the pool lives here rather than in the data-loader workers.
_POOL = {'n': 0, 'ex': None}


def set_coupling_workers(n: int) -> None:
    """Processes for the assignments of couple_noise (0 = solve in-process). Call before training starts."""
    if _POOL['ex'] is not None:
        _POOL['ex'].shutdown(wait=False, cancel_futures=True)
    _POOL.update(n=max(0, int(n)), ex=None)


def _assign(cost):
    from scipy.optimize import linear_sum_assignment
    return linear_sum_assignment(cost)[1]


def _pool():
    """The assignment pool (None: solve in-process). Spawned processes: the trainer's process holds CUDA and threads,
    which forked children must not inherit."""
    if _POOL['n'] <= 1:
        return None
    if _POOL['ex'] is None:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        _POOL['ex'] = ProcessPoolExecutor(max_workers=_POOL['n'], mp_context=mp.get_context('spawn'))
    return _POOL['ex']


def _assign_all(costs):
    ex = _pool() if len(costs) > 1 else None
    return [_assign(c) for c in costs] if ex is None else list(ex.map(_assign, costs))


def _costs(z1, eps, how, xyz_weight):
    a, b = z1.detach().float(), eps.detach().float()
    if how == 'ot_xyz':
        w = xyz_weight.to(a.device).float() if xyz_weight is not None else 1.0
        a, b = a[..., :3] * w, b[..., :3] * w
    return list(torch.cdist(a, b).square().cpu().numpy())


class PairedNoise:
    """A batch's prior noise, its pairing with the targets z1 already submitted to the pool (couple_noise ahead of
    time: the trainer starts the next batch's pairing before it trains on the current one). result() -> eps (B, N, C)
    reordered as couple_noise would."""

    def __init__(self, z1, cfg, how: str, xyz_weight=None):
        if how not in NOISE_COUPLINGS:
            raise ValueError(f'unknown noise coupling {how!r}; expected {NOISE_COUPLINGS}')
        self.eps, self.how, self.futs, self.costs = prior_noise(None, cfg, like=z1), how, None, None
        if how != 'independent':
            costs = _costs(z1, self.eps, how, xyz_weight)
            ex = _pool()
            if ex is None:
                self.costs = costs
            else:
                self.futs = [ex.submit(_assign, c) for c in costs]

    def result(self) -> torch.Tensor:
        if self.how == 'independent':
            return self.eps
        perms = [f.result() for f in self.futs] if self.futs is not None else [_assign(c) for c in self.costs]
        perm = torch.from_numpy(np.stack(perms)).to(self.eps.device)
        return torch.gather(self.eps, 1, perm[..., None].expand_as(self.eps))


def paired_ahead(batches, cfg, xyz_weight, device):
    """Yield (batch, PairedNoise) one batch late: each batch's pairing runs in the pool while the previous batch
    trains. batch['z1'] is moved to `device` here."""
    prev = None
    for b in batches:
        b['z1'] = b['z1'].to(device, non_blocking=True)
        cur = (b, PairedNoise(b['z1'], cfg, cfg.noise_coupling, xyz_weight))
        if prev is not None:
            yield prev
        prev = cur
    if prev is not None:
        yield prev


def couple_noise(z1: torch.Tensor, eps: torch.Tensor, how: str = 'independent',
                 xyz_weight: torch.Tensor | None = None) -> torch.Tensor:
    """eps (B, N, C) with its rows reordered per sample so that row i is the noise paired with Gaussian i.

    'independent' returns eps unchanged. 'ot_xyz': the assignment minimising the summed squared centre distance,
    the centre channels weighted by `xyz_weight` (3,) -- the per-axis std, so the cost is isotropic in mm.
    'ot_all': the same over all channels of the normalised space. A permutation: the noise set is unchanged.
    The B assignments are solved in parallel (set_coupling_workers)."""
    if how == 'independent':
        return eps
    if how not in NOISE_COUPLINGS:
        raise ValueError(f'unknown noise coupling {how!r}; expected {NOISE_COUPLINGS}')
    perm = torch.from_numpy(np.stack(_assign_all(_costs(z1, eps, how, xyz_weight)))).to(eps.device)
    return torch.gather(eps, 1, perm[..., None].expand_as(eps))


def interpolate(z1: torch.Tensor, eps: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """z_t = (1 - t) eps + t z_1, with t broadcast over (B, N, C)."""
    tt = t.view(-1, *([1] * (z1.dim() - 1)))
    return (1.0 - tt) * eps + tt * z1


def velocity_from_x(zhat1: torch.Tensor, z_t: torch.Tensor,
                    t: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """v_t = (zhat_1 - z_t) / (1 - t)."""
    tt = t.view(-1, *([1] * (z_t.dim() - 1)))
    return (zhat1 - z_t) / (1.0 - tt).clamp_min(eps)


# --------------------------------------------------------------------------- #
# Losses
# --------------------------------------------------------------------------- #

def channel_weights(cfg, device) -> torch.Tensor | None:
    """Per-channel loss weights, or None when every channel counts equally.

    Only the semantic channels can be reweighted: with 64 DINOv2 + 4 label
    channels next to 12 geometry/appearance ones, an unweighted mean would put
    85% of the loss on semantics.
    """
    w = float(getattr(cfg, 'semantic_loss_weight', 1.0))
    base = getattr(cfg, 'base_channels', None)
    if base is None or w == 1.0 or base >= cfg.c_gaussian:
        return None
    v = torch.ones(cfg.c_gaussian, device=device)
    v[base:] = w
    return v


def flow_matching_loss(zhat1: torch.Tensor, z_t: torch.Tensor, z1: torch.Tensor,
                       eps_noise: torch.Tensor, t: torch.Tensor,
                       prediction: str = 'x',
                       channel_weight: torch.Tensor | None = None) -> torch.Tensor:
    """L_FM = || (zhat_1 - z_t)/(1 - t) - (z_1 - eps) ||_2^2.

    Worth knowing what this actually is. Substituting z_t = (1-t) eps + t z_1:

        (zhat_1 - z_t)/(1-t) - (z_1 - eps)
            = [zhat_1 - (1-t)eps - t z_1 - (1-t)z_1 + (1-t)eps] / (1-t)
            = (zhat_1 - z_1) / (1 - t)

    so, exactly,

        L_FM = || zhat_1 - z_1 ||^2 / (1 - t)^2

    The flow matching loss under x-prediction *is* an x-prediction MSE, weighted
    by 1/(1-t)^2. That weight diverges as t -> 1 (verified numerically: at
    t = 0.9999 the loss is 1e8 times the plain MSE), which is why
    `sample_timesteps` caps t. The velocity form is kept here because it is what
    the paper writes; the two are numerically identical.
    """
    v_pred = velocity_from_x(zhat1, z_t, t)
    v_true = z1 - eps_noise
    if prediction == 'v':
        # Plain velocity MSE, uniform in t (SiT, SD3, LightningDiT). The
        # argument is still called zhat1 for compatibility; under 'v' it holds
        # the predicted velocity.
        se = (zhat1 - v_true) ** 2
    elif prediction == 'x':
        se = (v_pred - v_true) ** 2
    else:
        raise ValueError(f'unknown prediction {prediction!r}; expected {PREDICTIONS}')
    if channel_weight is None:
        return se.mean()
    # Normalised so uniform weights reproduce the plain mean exactly.
    return (se * channel_weight).mean() / channel_weight.mean()


def render_weight(t: torch.Tensor, scale: float = 50.0, knee: float = 0.9,
                  power: float = 5.0) -> torch.Tensor:
    """w(t) = 50 * (min(1, t / 0.9))^5.

    Near t = 0 the prediction is unreliable and a photometric loss gives noisy
    gradients, so the weight is ~0; it saturates once t passes the knee.
    """
    return scale * torch.clamp(t / knee, max=1.0) ** power


def combined_loss(zhat1, z_t, z1, eps_noise, t, r_held=None, r_seen=None,
                  cfg=None) -> tuple[torch.Tensor, dict]:
    """L = L_FM + w(t) * (R_Held + R_Seen).

    `r_held` / `r_seen` are per-sample L1 rendering errors, (B,). Pass None to
    train on the flow matching term alone (the ablation in Table 3 shows this
    costs 1.83 dB, so it is not optional in practice).
    """
    l_fm = flow_matching_loss(zhat1, z_t, z1, eps_noise, t)
    total = l_fm
    parts = {'l_fm': float(l_fm.detach())}

    if r_held is not None or r_seen is not None:
        scale = cfg.render_weight_scale if cfg else 50.0
        knee = cfg.render_weight_knee if cfg else 0.9
        power = cfg.render_weight_power if cfg else 5.0
        w = render_weight(t, scale, knee, power)
        r = torch.zeros_like(w)
        if r_held is not None:
            r = r + r_held
            parts['r_held'] = float(r_held.mean().detach())
        if r_seen is not None:
            r = r + r_seen
            parts['r_seen'] = float(r_seen.mean().detach())
        render_term = (w * r).mean()
        total = total + render_term
        parts['render_weighted'] = float(render_term.detach())

    parts['total'] = float(total.detach())
    return total, parts


# --------------------------------------------------------------------------- #
# Sampling
# --------------------------------------------------------------------------- #

@torch.no_grad()
def euler_sample(denoiser, shape, image_tokens, cfg, device,
                 guidance=None, generator=None, trajectory=None,
                 n_frames: int = 0) -> torch.Tensor:
    """Integrate the velocity field from noise to data (Sec. 3.6).

    "Starting from z_{t=0} = eps ~ N(0, I), we integrate the learned velocity
    field with 50 Euler steps (dt = 0.02). At each step, the model predicts
    zhat_1, from which the velocity is computed and the state updated.
    Classifier-free guidance and photometric gradient guidance are applied at
    every step."

    Args:
        denoiser:     the `FRGDenoiser`.
        shape:        (B, N, C).
        image_tokens: (B, L, d) conditioning, or None for unconditional.
        guidance:     optional `Guidance` object applying CFG and photometric
                      gradient guidance.

        trajectory:   optional list. If given, the integration state `z` is
                      appended at `n_frames` evenly spaced points (plus the
                      final state), on CPU. This is the literal path from noise
                      to sample -- at t it holds (1-t)*eps + t*z1 -- so early
                      frames really are noise rather than a blurred preview.
        n_frames:     how many intermediate states to record.

    Returns:
        (B, N, C) the integrated end state, in normalised parameter space.
        Under x-prediction the last Euler step lands exactly on zhat_1; under
        v-prediction it is the ODE endpoint.
    """
    B = shape[0]
    z = sampler_start(shape, cfg, device=device, generator=generator)
    dt = 1.0 / cfg.n_sampling_steps

    every = (max(1, cfg.n_sampling_steps // n_frames)
             if (trajectory is not None and n_frames > 0) else 0)

    for step in range(cfg.n_sampling_steps):
        if every and step % every == 0:
            trajectory.append(z.detach().float().cpu())
        t = torch.full((B,), step * dt, device=device)

        if guidance is not None:
            zhat1, grad_seen = guidance.predict(denoiser, z, t, image_tokens)
        else:
            zhat1, grad_seen = denoiser(z, t, image_tokens), None

        v = model_to_velocity(zhat1, z, t, getattr(cfg, 'prediction', 'x'))
        z = z + dt * v

        # Sec. 3.3: z_{t+dt} = z_t + dt v_t - lambda_PG * grad_z R_Seen
        if guidance is not None and grad_seen is not None:
            z = z - cfg.lambda_pg * grad_seen

    if every:
        trajectory.append(z.detach().float().cpu())
    return z
