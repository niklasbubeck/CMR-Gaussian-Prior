"""
Meta-learning paradigm: Reptile (Nichol, Achiam & Schulman, "On First-Order Meta-Learning Algorithms", 2018), applied to
all weights of a coordinate MLP, as in "Learned Initializations for Optimizing Coordinate-Based Neural
Representations" (Tancik et al., CVPR 2021).

  task         one subject's cine CMR, i.e. the function (x, y, z, cardiac phase) -> intensity sampled by its
               heart-centred, cropped SAX slices and frames (the sampling region of the shared data package)
  inner loop   K steps of the fine-tuning optimiser from the shared initialisation theta on random voxels of the
               subject (a fresh batch per step): per-subject Adam with fresh moments at every outer step and the
               constant inner learning rate (default: the recipe's fine-tuning lr for the network's compression), or
               plain gradient descent;  phi_0 = theta,  phi_k+1 = phi_k - update_k
  outer loop   move theta towards the adapted weights of a meta-batch of subjects: the pseudo-gradient
               g = theta - mean_s phi_K,s goes to the outer optimiser (shared/optim.py; --optimizer sgd with lr eps is
               the plain Reptile update theta <- theta + eps (mean_s phi_K,s - theta), Adam the variant Nichol et al.
               suggest)
No query set and no back-propagation through the inner loop: first order, memory independent of K, so the inner loop
can be long. With K = 1 and gradient descent the pseudo-gradient is the mean gradient, i.e. joint fitting of all
subjects with one network; from K = 2 on it also rewards gradients of different batches of a subject that agree (fast
adaptation; Nichol et al., Sec. 5). Since the inner loop is the start of the per-subject fitting finetune.py runs (same
optimiser, lr and batch type), theta is meta-trained for the procedure it is then used with; the larger K, the longer
the horizon it is trained for.

theta ends up near the manifold of cine CMR images: from it, gradient steps fit a new subject faster than from a random
initialisation. finetune.py measures this, and how long it lasts, for every checkpoint along meta-training.

Batches: one shared.sampler.VoxelSampler batch per outer step, drawn with K x --inner-points voxels per subject and
split along the voxels into the K inner batches (i.i.d. uniform draws, so one large draw split is the same as separate
draws; the sampler's epoch order, seeding and resuming carry over unchanged).
Point-spread function: every voxel comes with the PSF's Monte Carlo samples (shared/psf.py); the network runs at all of
them and the per-voxel mean is the prediction.
All subjects of a meta-batch run in parallel: every parameter gets a leading subject dimension, the loss is the sum of
the per-subject mean losses (so each subject's gradient is its own) and SubjectOptimizer keeps per-subject optimiser
states -- the same batched fitting finetune.py uses.
"""
from dataclasses import dataclass, fields
from types import SimpleNamespace

import torch
import torch.nn as nn

from implicit_baselines.shared import optim, psf as psf_lib, runtime
from models import INR

INNER_OPTIMIZERS = ("adam", "sgd")


@dataclass
class ReptileConfig:
    # Defaults (2026-11-17): the inner loop is the first K = 128 steps of the single-subject SIREN baseline's
    # fine-tuning (shared/recipe.py, the compression study): Adam, a 50-step linear warm-up to the recipe lr 1e-3, then
    # an exponential decay towards 1e-5 over 10k steps, 8192 voxels x the PSF samples per step.
    inner_steps: int = 128                    # K
    inner_lr: float | None = None             # None: the recipe's fine-tuning lr (resolved by meta_train.py)
    inner_optimizer: str = "adam"             # adam (fresh moments per outer step) | sgd
    inner_points: int = 8192                  # voxels per subject per inner step (x the PSF samples: network points)
    inner_lr_schedule: str = "exponential"    # inner step t's lr: inner_lr x the schedule's factor at step t of
    inner_schedule_steps: int = 10_000        # a fine-tuning run this long (the inner loop = its first K steps)
    inner_lr_min_factor: float = 0.01         # the decaying schedules' factor at that run's last step
    inner_warmup_steps: int = 50              # that run's linear warm-up (recipe: 0.5 % of its steps)

    # runs saved before a field existed used the behaviour of the time: a constant inner lr without warm-up
    LEGACY = dict(inner_lr_schedule="constant", inner_warmup_steps=0, inner_lr_min_factor=0.1)

    @classmethod
    def from_dict(cls, d: dict) -> "ReptileConfig":
        names = {f.name for f in fields(cls)}
        kw = {k: v for k, v in d.items() if k in names}
        for k, v in cls.LEGACY.items():
            kw.setdefault(k, v)
        return cls(**kw)

    @property
    def points_per_subject(self) -> int:
        """Voxels per subject drawn per outer step."""
        return self.inner_steps * self.inner_points


def add_reptile_args(ap) -> None:
    c = ReptileConfig()
    g = ap.add_argument_group("meta-learning (Reptile)")
    g.add_argument("--inner-steps", type=int, default=c.inner_steps,
                   help="Inner steps K per outer step: the fine-tuning horizon theta is meta-trained for. "
                        "Default: %(default)s")
    g.add_argument("--inner-lr", type=float, default=c.inner_lr,
                   help="Inner peak learning rate (scheduled by --inner-lr-schedule). Default: the recipe's "
                        "fine-tuning lr (shared/recipe.py: 1e-3; meant for Adam, so set it with --inner-optimizer sgd)")
    g.add_argument("--inner-optimizer", choices=INNER_OPTIMIZERS, default=c.inner_optimizer,
                   help="Per-subject optimiser of the inner loop: adam (fresh moments every outer step, as a "
                        "fine-tuning run starts) or sgd. Default: %(default)s")
    g.add_argument("--inner-points", type=int, default=c.inner_points,
                   help="Random voxels per subject per inner step. Default: %(default)s")
    g.add_argument("--inner-lr-schedule", choices=("constant", "exponential", "cosine", "linear"),
                   default=c.inner_lr_schedule,
                   help="Inner step t (0-based) uses --inner-lr x this schedule's factor at step t of a fine-tuning run "
                        "of --inner-schedule-steps steps with an --inner-warmup-steps linear warm-up "
                        "(shared/runtime.lr_factor), decaying to --inner-lr-min-factor x --inner-lr at its last step: "
                        "the inner loop is the first K steps of that run (default: the SIREN recipe's). "
                        "Default: %(default)s")
    g.add_argument("--inner-schedule-steps", type=int, default=c.inner_schedule_steps,
                   help="Length of that fine-tuning run. Default: %(default)s")
    g.add_argument("--inner-lr-min-factor", type=float, default=c.inner_lr_min_factor,
                   help="Its final lr factor (0.01: 1e-3 -> 1e-5). Default: %(default)s")
    g.add_argument("--inner-warmup-steps", type=int, default=c.inner_warmup_steps,
                   help="Its linear warm-up (steps; the recipe's 0.5 %% of 10k). Default: %(default)s")


def reptile_config(args) -> ReptileConfig:
    if args.inner_steps < 1:
        raise SystemExit("--inner-steps must be >= 1")
    return ReptileConfig(inner_steps=args.inner_steps, inner_lr=args.inner_lr, inner_optimizer=args.inner_optimizer,
                         inner_points=args.inner_points, inner_lr_schedule=args.inner_lr_schedule,
                         inner_schedule_steps=args.inner_schedule_steps, inner_lr_min_factor=args.inner_lr_min_factor,
                         inner_warmup_steps=args.inner_warmup_steps)


def inner_lr_factors(cfg: ReptileConfig) -> list[float]:
    """The lr factor of each of the K inner steps: steps 0 .. K-1 of the --inner-lr-schedule fine-tuning run (with
    its warm-up)."""
    f = runtime.lr_factor(SimpleNamespace(lr_schedule=cfg.inner_lr_schedule, warmup_steps=cfg.inner_warmup_steps,
                                          lr_min_factor=cfg.inner_lr_min_factor, lr_step_every=0, lr_gamma=0.5),
                          cfg.inner_schedule_steps)
    return [f(t) for t in range(cfg.inner_steps)]


class MetaLearner(nn.Module):
    """The INR (its parameters are theta) with the Reptile settings (checkpoints keep the state dict keys net.*)."""

    def __init__(self, net: INR, cfg: ReptileConfig):
        super().__init__()
        if cfg.inner_optimizer not in INNER_OPTIMIZERS:
            raise ValueError(f"unknown inner optimizer {cfg.inner_optimizer}")
        self.net, self.cfg = net, cfg


def expand(params: dict, S: int) -> dict:
    """Per-subject copies of shared parameters, (...) -> (S, ...), detached (the weights SubjectOptimizer updates)."""
    return {k: v.detach().unsqueeze(0).repeat(S, *[1] * v.dim()) for k, v in params.items()}


def mse(pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Per-subject mean squared error: (S, P), (S, P) -> (S,)."""
    return (pred.float() - y).square().mean(-1)


class SubjectOptimizer:
    """Optimiser of per-subject weights {name: (N, ...)} that updates only the rows of a batch's subjects, each subject
    with its own state (Adam moments and step count): fitting a subset of subjects per step is exactly per-subject
    optimisation. kind: adam / sgd with lr, or muon: each
    subject's hidden weight matrices (muon_keys) with Muon (shared.optim.batched_muon_update, settings muon), the rest
    with Adam (lr). The Reptile inner loop (adam / sgd) and finetune.py use it."""

    def __init__(self, params: dict, kind: str, lr: float, betas=(0.9, 0.999), eps: float = 1e-8,
                 muon: dict | None = None, muon_keys=()):
        self.params, self.kind, self.lr, self.betas, self.eps = params, kind, lr, betas, eps
        self.muon, self.muon_keys = muon, set(muon_keys) if kind == "muon" else set()
        if kind == "muon":
            self.buf = {k: torch.zeros_like(params[k]) for k in self.muon_keys}
        if kind in ("adam", "muon"):
            self.m = {k: torch.zeros_like(v) for k, v in params.items()}
            self.v = {k: torch.zeros_like(v) for k, v in params.items()}
            self.t = torch.zeros(next(iter(params.values())).shape[0], device=next(iter(params.values())).device)

    @torch.no_grad()
    def step(self, subj: torch.Tensor, grads: dict, factor: float = 1.0) -> None:
        """Update the weights of subjects subj with their gradients {name: (S, ...)}; factor: the lr schedule."""
        if self.kind in ("adam", "muon"):
            self.t[subj] += 1
            b1, b2 = self.betas
        for k, g in grads.items():
            p = self.params[k]
            if k in self.muon_keys:                       # per-subject Muon on the hidden matrices
                buf = self.buf[k][subj]
                upd = factor * self.muon["muon_lr"] * optim.batched_muon_update(g, buf, self.muon)
                self.buf[k][subj] = buf
            elif self.kind == "sgd":
                upd = factor * self.lr * g
            else:
                t = self.t[subj].view(-1, *[1] * (g.dim() - 1))
                m = b1 * self.m[k][subj] + (1 - b1) * g
                v = b2 * self.v[k][subj] + (1 - b2) * g * g
                self.m[k][subj], self.v[k][subj] = m, v
                upd = factor * self.lr * (m / (1 - b1 ** t)) / ((v / (1 - b2 ** t)).sqrt() + self.eps)
            p[subj] = p[subj] - upd


def fit_step(fwd, params: dict, opt: SubjectOptimizer, batch, factor: float, amp_dtype, device,
             psf_k: int = 1) -> torch.Tensor:
    """One fitting step on a batch (subject indices, normalised coordinates (S, P * psf_k, 4), intensities (S, P)):
    the per-subject MSE of the PSF-averaged predictions, the batch subjects' weights updated. Returns the detached mean
    MSE before the update, without synchronising."""
    subj, x, y = batch
    p = {k: v[subj].requires_grad_() for k, v in params.items()}
    with runtime.autocast(device, amp_dtype):
        loss = mse(psf_lib.observe(fwd(x, p).float(), psf_k), y)
    grads = torch.autograd.grad(loss.sum(), list(p.values()))
    opt.step(subj, dict(zip(p, grads)), factor)
    return loss.detach().mean()


def inner_loop(meta: MetaLearner, fwd, phi: dict, batches, amp_dtype, device, psf_k: int = 1) -> list[torch.Tensor]:
    """The K inner steps on per-subject weights phi {name: (S, ...)} (updated in place) with a fresh inner optimiser,
    one step per (x (S, P * psf_k, 4), y (S, P)) in batches. Returns the mean losses before each step (detached)."""
    c = meta.cfg
    opt = SubjectOptimizer(phi, c.inner_optimizer, c.inner_lr)
    subj = torch.arange(next(iter(phi.values())).shape[0], device=device)
    factors = inner_lr_factors(c)
    return [fit_step(fwd, phi, opt, (subj, x, y), factors[min(t, len(factors) - 1)], amp_dtype, device, psf_k)
            for t, (x, y) in enumerate(batches)]


def meta_step(meta: MetaLearner, fwd, batch, opts, scheds, amp_dtype, device: torch.device,
              clip_grad: float = 0.0, psf_k: int = 1) -> torch.Tensor:
    """One outer step on a batch (subject indices, coordinates (S, K * inner_points * psf_k, 4), intensities
    (S, K * inner_points)): the voxels are split into the K inner batches (module docstring), every subject runs the
    inner loop from theta, and the outer optimisers step on the pseudo-gradient theta - mean_s phi_K,s. Returns the
    detached (MSE at theta, MSE before the last inner step, pseudo-gradient norm) without synchronising."""
    subj, x, y = batch
    K, n, m = meta.cfg.inner_steps, meta.cfg.inner_points, psf_k
    theta = dict(meta.net.params)
    phi = expand(theta, len(subj))
    losses = inner_loop(meta, fwd, phi, [(x[:, k * n * m:(k + 1) * n * m], y[:, k * n:(k + 1) * n]) for k in range(K)],
                        amp_dtype, device, psf_k)
    for o in opts:                                        # the outer optimisers (shared/optim.py)
        o.zero_grad(set_to_none=True)
    with torch.no_grad():
        for k, p in theta.items():
            p.grad = p - phi[k].mean(0)
    grad_norm = torch.nn.utils.clip_grad_norm_(meta.parameters(), clip_grad if clip_grad > 0 else float("inf"))
    for o in opts:
        o.step()
    for s in scheds:
        s.step()
    return torch.stack([losses[0], losses[-1], grad_norm.float()])


def adapt(meta: MetaLearner, fwd, sampler, n_subjects: int, amp_dtype, device: torch.device, psf_k: int = 1):
    """theta and the result of the K inner steps from theta for every subject of a sampler that draws all of them each
    batch (inner-point batches, normalised coordinates): (phi_0, phi_K), {name: (S, ...)}."""
    phi0 = expand(dict(meta.net.params), n_subjects)
    phi = {k: v.clone() for k, v in phi0.items()}
    inner_loop(meta, fwd, phi, (sampler.next()[1:] for _ in range(meta.cfg.inner_steps)), amp_dtype, device, psf_k)
    return phi0, phi
