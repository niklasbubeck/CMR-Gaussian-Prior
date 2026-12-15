"""
Static per-subject fitting of the canonical primitive set.

Per-subject optimisation, not a trained model: 16 subjects is a smoke test, and
the generative half of the proposal needs the 500/5000 cohort. This is the
Phase I go/no-go gate -- does the representation preserve the measurements.

The model is `Gaussian3D`: one cardiac phase, twelve parameters per primitive,
no time axis. Motion is a separate representation (`model/gaussians4d.py`), not
a deformation of this one, so nothing here is carrying inert temporal state.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn.functional as F

from ..model.gaussians3d import Gaussian3D, Gaussian3DConfig
from ..data.loading import Subject
from .fitters import build_densifier
from ..evaluation.metrics import psnr, ssim3d
from ..data.init import initialise
from ..model.render import evaluate_knn, knn_indices, scatter_to_volume
from ..model.psf import blur as psf_blur, psf_covariance


@dataclass
class FitConfig:
    n_primitives: int = 20_000
    length_scale_mm: float = 60.0

    iters: int = 3000
    n_samples: int = 20_000
    k_neigh: int = 32

    # --- neighbour search ---------------------------------------------------
    # 96% of an iteration is `knn_indices`: a 20k x 8k distance matrix (655 MB)
    # built and reduced from scratch every step. Primitives move ~0.2 mm per
    # iteration, so the neighbour lists barely change between steps. Caching
    # them for the *whole ROI* -- 67 MB at int32 for 524k voxels -- lets each
    # iteration gather instead of search. The cache is refreshed on a schedule
    # and always immediately after a densification round, which is when the
    # indices actually go stale.
    # Measured on one subject, H=3, fpi=2, 11k temporal iterations:
    # 445 s -> 323 s with the cache (1.38x), 307 s adding bf16 (1.45x), at a
    # cost of 0.03 dB. Not the ~5x a naive reading of "the search is 96% of
    # evaluate_knn" suggests: that 96% is of the isolated forward call, while a
    # training step also pays backward and the optimiser. In a real iteration
    # the search is ~11.8 ms of ~34 ms, so removing it entirely caps out near
    # 1.5x. What is left is backward, and neither fused Adam (0.94x) nor
    # replacing the Cholesky solve with the analytic inverse (0.90x) helps.
    knn_cache: bool = False
    knn_refresh: int = 200          # iterations between refreshes once settled
    knn_refresh_densify: int = 100  # while the set is still being reshaped
    knn_search_dtype: str = ''      # '', 'bfloat16' or 'float16'

    lr_mu: float = 1e-3
    lr_log_s: float = 5e-3
    lr_quat: float = 1e-3
    lr_logit_w: float = 5e-2
    lr_feat: float = 1e-2

    lambda_scale: float = 1e-2
    min_scale_mm: float = 0.5
    max_scale_mm: float = 12.0

    # --- forward model --------------------------------------------------------
    # False: every voxel is a point sample of the field at its centre. True: the
    # field seen through the slice profile (Gaussian PSF, FWHM = slice thickness
    # along the normal, one pixel in-plane) -- `model/psf.py`. Training,
    # `evaluate` and `render_volumes` all go through it, so reported PSNRs are
    # of the forward model against the acquired data.
    psf: bool = False
    psf_thickness_mm: float = 8.0

    # --- rendering --------------------------------------------------------------
    # False: partition of unity, sum w g f / sum w g (intensities on [-1, 1]).
    # True: plain additive sum, sum w g f, on the [0, 1] scale with zero offset
    # (background and air are ~0 there) and mapped back to [-1, 1], so every
    # reported number stays on one scale. The amplitude is w * feat; keeping w as
    # a factor keeps MCMC's w / N relocation exact, since the sum is linear in w.
    additive: bool = False

    # --- optimisation ------------------------------------------------------------
    # 'l1' (production) or 'mse' (what PSNR measures).
    loss: str = 'l1'
    # Every learning rate follows a cosine from 1 to `lr_final_factor` over the
    # iterations after densification ends (1.0 = constant, the production setting).
    lr_final_factor: float = 1.0

    # --- which fitting strategy: 'heuristic' (3DGS), 'mcmc', or 'none' ------
    fitter: str = 'heuristic'

    # --- shared schedule ----------------------------------------------------
    densify: bool = True
    densify_from: int = 500
    densify_until_frac: float = 0.75
    densify_every: int = 200

    # --- heuristic (3DGS) only ---------------------------------------------
    # Fraction of primitives densified per round. A percentile rather than an
    # absolute gradient threshold: gradient magnitude depends on K, on the
    # sample count and on how far the fit has converged, so a fixed threshold
    # would need retuning for every point on the primitive-budget sweep.
    densify_percent: float = 0.05
    split_scale_mm: float = 4.0
    prune_weight: float = 0.02
    max_primitives: int = 200_000

    # --- mcmc only (defaults from the reference implementation) ------------
    cap_max: int = 0             # 0 -> use n_primitives as the cap
    opacity_reg: float = 0.01
    scale_reg: float = 0.01
    noise_lr: float = 5e-5
    dead_weight: float = 0.005   # below this a primitive counts as dead
    noise_k: float = 100.0       # gate sharpness
    noise_w0: float = 0.005      # gate midpoint
    growth_rate: float = 1.05    # set expands 5% per round, up to cap_max

    log_every: int = 250
    seed: int = 0


# --------------------------------------------------------------------------- #
# Fitter
# --------------------------------------------------------------------------- #

class StaticFitter:
    """Fits one subject's canonical primitive set to its dense volume."""

    def __init__(self, subject: Subject, cfg: FitConfig, device: str = 'cuda'):
        self.subject = subject
        self.cfg = cfg
        self.device = torch.device(device if torch.cuda.is_available() or device == 'cpu'
                                   else 'cpu')
        torch.manual_seed(cfg.seed)

        gcfg = Gaussian3DConfig(
            n_primitives=cfg.n_primitives,
            n_channels=1,
            length_scale_mm=cfg.length_scale_mm)
        self.model = Gaussian3D(gcfg).to(self.device)
        self.init_report = initialise(self.model, subject, cfg.length_scale_mm,
                                      seed=cfg.seed)

        self.coords, self.target_i, self.ijk = subject.volume_points(
            cfg.length_scale_mm, device=self.device)
        self._psf = (torch.as_tensor(psf_covariance(subject.affine, subject.R, cfg.length_scale_mm,
                                                    cfg.psf_thickness_mm),
                                     dtype=torch.float32, device=self.device)
                     if getattr(cfg, 'psf', False) else None)
        if getattr(cfg, 'additive', False):
            self._init_additive_amplitudes()

        self._nbr = None            # (n_roi, k) int32 cache, or None
        self._nbr_age = 0
        self._build_optimiser()

        # The fitting strategy. `mcmc` caps the set at `n_primitives` unless
        # `cap_max` says otherwise, so the budget you ask for is the budget you
        # get -- which is what Phase II needs.
        if cfg.cap_max <= 0:
            cfg.cap_max = cfg.n_primitives
        self.densifier = (build_densifier(cfg.fitter, cfg) if cfg.densify
                          else None)
        if self.densifier is not None:
            self.densifier.attach(self)

    # ------------------------------------------------------------ plumbing --
    def _build_optimiser(self):
        c = self.cfg
        lrs = {'mu': c.lr_mu, 'log_s': c.lr_log_s, 'quat': c.lr_quat,
               'logit_w': c.lr_logit_w, 'feat': c.lr_feat}
        groups = [{'params': [getattr(self.model, n)], 'lr': lr, 'name': n}
                  for n, lr in lrs.items()]
        self.opt = torch.optim.Adam(groups, eps=1e-15)

    @property
    def search_dtype(self):
        n = getattr(self.cfg, 'knn_search_dtype', '')
        return getattr(torch, n) if n else None

    @torch.no_grad()
    def refresh_neighbours(self):
        """Recompute the whole-ROI neighbour cache against the current set."""
        self._nbr = knn_indices(self.coords, self.model.mu.detach(),
                                self.cfg.k_neigh,
                                search_dtype=self.search_dtype).to(torch.int32)
        self._nbr_age = 0

    def _neighbours(self, idx_samples):
        """Cached neighbour rows for these samples, or None to search inline.

        With the cache off but a narrow `knn_search_dtype` set, the search still
        has to happen -- just here rather than inside `evaluate_knn`, which has
        no dtype argument. Without this branch the flag would silently do
        nothing whenever the cache was disabled.
        """
        if not getattr(self.cfg, 'knn_cache', False):
            if self.search_dtype is None:
                return None
            return knn_indices(self.coords[idx_samples], self.model.mu.detach(),
                               self.cfg.k_neigh, search_dtype=self.search_dtype)
        if self._nbr is None:
            self.refresh_neighbours()
        return self._nbr[idx_samples].long()

    def _canonical_state(self):
        st = self.model.state()
        return self._through_psf(st['x'], st['Sigma'], st['w'], st['feat'])

    def _through_psf(self, x, Sigma, w, feat):
        """The primitives as the scanner sees them: unchanged, or blurred by the slice profile."""
        if self._psf is None:
            return x, Sigma, w, feat
        Sigma, w = psf_blur(Sigma, w, self._psf)
        return x, Sigma, w, feat

    def _mix(self, q, x, Sigma, w, feat, idx=None):
        """Rendered intensity at `q`, always on the [-1, 1] scale (see `FitConfig.additive`)."""
        if not getattr(self.cfg, 'additive', False):
            return evaluate_knn(q, x, Sigma, w, feat, k_neigh=self.cfg.k_neigh, idx=idx)
        out = evaluate_knn(q, x, Sigma, w, feat, k_neigh=self.cfg.k_neigh, idx=idx, normalise=False)
        return out * 2.0 - 1.0

    @torch.no_grad()
    def _init_additive_amplitudes(self):
        """Seeds start at their voxel's intensity, but in a sum overlapping kernels add up: divide each amplitude
        (on the [0, 1] scale) by the summed kernel weight at its own centre, so the initial render is ~the image."""
        x, Sigma, w, feat = self._canonical_state()
        D = evaluate_knn(x, x, Sigma, w, torch.ones_like(feat), k_neigh=self.cfg.k_neigh, normalise=False)
        self.model.feat.copy_(((feat + 1.0) / 2.0) / D.clamp_min(1e-3))

    # ---------------------------------------------------------------- loss --
    def _loss(self, idx_samples):
        x, Sigma, w, feat = self._canonical_state()
        q = self.coords[idx_samples]
        out = self._mix(q, x, Sigma, w, feat, idx=self._neighbours(idx_samples))

        l_int = (F.mse_loss(out[:, 0], self.target_i[idx_samples]) if getattr(self.cfg, 'loss', 'l1') == 'mse'
                 else F.l1_loss(out[:, 0], self.target_i[idx_samples]))

        # Keep primitives inside the range the data can actually resolve:
        # below half a voxel they are unconstrained, above ~12 mm they smear
        # the wall.
        s_mm = torch.exp(self.model.log_s) * self.cfg.length_scale_mm
        l_scale = (F.relu(s_mm - self.cfg.max_scale_mm).mean()
                   + F.relu(self.cfg.min_scale_mm - s_mm).mean())

        total = l_int + self.cfg.lambda_scale * l_scale
        if self.densifier is not None:
            total = total + self.densifier.extra_loss(self.model)
        parts = {'l1': l_int.detach(), 'scale': l_scale.detach()}
        return total, {k: float(v) for k, v in parts.items()}

    # --------------------------------------------------------------- train --
    def _run_callback(self, callback, it):
        """Run a monitoring callback and book its time separately, so it does not count as training."""
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        t = time.perf_counter()
        callback(it)
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        self.callback_s += time.perf_counter() - t

    def fit(self, verbose: bool = True, callback=None, callback_every: int = 100) -> dict:
        """Optimise. `callback(it)` (e.g. a PSNR probe) runs at it = 0, every `callback_every` iterations and at
        the end; its time is accumulated in `self.callback_s`, not in the training time."""
        cfg = self.cfg
        n_roi = self.coords.shape[0]
        densify_until = int(cfg.iters * cfg.densify_until_frac)
        history, t0 = [], time.time()
        self.callback_s = 0.0
        if callback is not None:
            self._run_callback(callback, 0)
        base_lr = [g['lr'] for g in self.opt.param_groups]
        decay_from = densify_until if self.densifier is not None else 0
        lr_final = getattr(cfg, 'lr_final_factor', 1.0)

        for it in range(1, cfg.iters + 1):
            if lr_final < 1.0 and it > decay_from:
                frac = (it - decay_from) / max(cfg.iters - decay_from, 1)
                fac = lr_final + (1.0 - lr_final) * 0.5 * (1.0 + math.cos(math.pi * frac))
                for g, lr in zip(self.opt.param_groups, base_lr):
                    g['lr'] = lr * fac
            idx = torch.randint(0, n_roi, (min(cfg.n_samples, n_roi),),
                                device=self.device)
            loss, parts = self._loss(idx)

            self.opt.zero_grad(set_to_none=True)
            loss.backward()

            active = self.densifier is not None and it < densify_until
            if active:
                self.densifier.after_backward(self.model)

            self.opt.step()

            if active:
                self.densifier.after_step(self.model)
                if it >= cfg.densify_from and it % cfg.densify_every == 0:
                    self.densifier.update(self.model, it)
                    if cfg.knn_cache:
                        # Relocation reuses slots and growth appends, so every
                        # cached row is suspect the moment the set changes.
                        self.refresh_neighbours()

            if cfg.knn_cache:
                self._nbr_age += 1
                every = (cfg.knn_refresh_densify if active else cfg.knn_refresh)
                if self._nbr_age >= every:
                    self.refresh_neighbours()

            if verbose and (it % cfg.log_every == 0 or it == 1):
                K = self.model.mu.shape[0]
                print(f'  [{self.subject.subject_id}] iter {it:5d}/{cfg.iters}  '
                      f'loss {float(loss.detach()):.4f}  l1 {parts["l1"]:.4f}  K {K}')
                history.append({'iter': it, 'loss': float(loss), **parts,
                                'n_primitives': K})
            if callback is not None and (it % callback_every == 0 or it == cfg.iters):
                self._run_callback(callback, it)

        return {
            'fit_seconds': round(time.time() - t0, 1),
            'final_n_primitives': int(self.model.mu.shape[0]),
            'history': history,
            'init': self.init_report,
            'densifier': (self.densifier.report() if self.densifier is not None
                          else {'fitter': 'none'}),
        }

    # ----------------------------------------------------------- evaluate --
    @torch.no_grad()
    def evaluate(self, chunk: int = 32768) -> dict:
        """Render the volume and score it against the source."""
        x, Sigma, w, feat = self._canonical_state()
        outs = []
        for s in range(0, self.coords.shape[0], chunk):
            outs.append(self._mix(self.coords[s:s + chunk], x, Sigma, w, feat))
        pred = torch.cat(outs, dim=0)[:, 0]

        shape = tuple(self.subject.intensity.shape)
        vol_pred = scatter_to_volume(pred, self.ijk, shape)
        vol_true = torch.as_tensor(self.subject.intensity, device=self.device)

        return {
            'psnr': round(psnr(pred, self.target_i), 3),
            'ssim': round(ssim3d(vol_pred, vol_true), 4),
            'mae': round(float((pred - self.target_i).abs().mean()), 5),
            'n_primitives': int(self.model.mu.shape[0]),
            'n_voxels': int(self.coords.shape[0]),
        }

    def save_checkpoint(self, path):
        """The fitted primitive set, enough to re-render without refitting."""
        torch.save({
            'state_dict': self.model.state_dict(),
            'cfg': asdict(self.cfg),
            'subject_id': self.subject.subject_id,
            'n_primitives_final': int(self.model.mu.shape[0]),
            'cardiac_frame': {'R': self.subject.R.tolist(),
                              'origin': self.subject.origin.tolist()},
        }, path)
        return path

    @torch.no_grad()
    def render_volumes(self, chunk: int = 32768):
        """The rendered intensity volume on the source grid."""
        x, Sigma, w, feat = self._canonical_state()
        outs = []
        for s in range(0, self.coords.shape[0], chunk):
            outs.append(self._mix(self.coords[s:s + chunk], x, Sigma, w, feat))
        out = torch.cat(outs, dim=0)
        shape = tuple(self.subject.intensity.shape)
        return scatter_to_volume(out[:, 0], self.ijk, shape, fill=-1.0).cpu().numpy()
