"""
Densification as in the original 3D Gaussian Splatting (Kerbl et al. 2023).

The idea in one sentence: primitives whose position keeps receiving a large
gradient are ones the fit wants to move but cannot, which means one primitive is
being asked to explain more than it can -- so give that region more primitives.

Three moves, applied every `densify_every` iterations:

  clone   high-gradient *small* primitive -> duplicate it.
          Adds detail at the current scale.
  split   high-gradient *large* primitive -> replace with two smaller children,
          scattered inside the parent. Adds detail by subdividing.
  prune   weight below `prune_weight` -> delete. A hard removal.

This is the familiar baseline. Its weakness is that all three moves are
threshold-triggered, and the thresholds do not transfer: gradient magnitude
depends on the primitive count, the sample count and how converged the fit is.
The original uses an absolute gradient threshold; this implementation uses a
*percentile* (`densify_percent`) so the same setting works across a
primitive-budget sweep without retuning. That is a deviation from the paper,
made because the absolute version needed a different threshold at every budget.

Nothing here preserves the rendered image across a move -- a clone genuinely
changes the output, and the fit repairs it over the following iterations. That
is the substantive difference from `mcmc.py`.
"""

from __future__ import annotations

import math

import torch

from ...model.gaussians3d import quat_to_rotmat
from .base import Densifier


class HeuristicDensifier(Densifier):
    name = 'heuristic'

    # -------------------------------------------------------------- state --
    def reset(self):
        """Gradient statistics are per-primitive, so they reset when K changes."""
        K = self.fitter.model.mu.shape[0]
        self.grad_accum = torch.zeros(K, device=self.device)
        self.grad_count = torch.zeros(K, device=self.device)

    # -------------------------------------------------------------- hooks --
    @torch.no_grad()
    def after_backward(self, model):
        """Accumulate the positional gradient magnitude.

        Only primitives that were near a sampled query point get a gradient, so
        `grad_count` tracks how often each one was actually involved -- without
        it, rarely-sampled primitives would look artificially quiet.
        """
        g = model.mu.grad
        if g is None:
            return
        norm = g.norm(dim=-1)
        touched = norm > 0
        self.grad_accum[touched] += norm[touched]
        self.grad_count[touched] += 1

    @torch.no_grad()
    def update(self, model, iteration):
        cfg = self.cfg
        K = model.mu.shape[0]
        headroom = cfg.max_primitives - K

        if headroom > 0:
            self._densify(model, K, headroom)
        self._prune(model)

    # ------------------------------------------------------------- moves --
    @torch.no_grad()
    def _densify(self, model, K, headroom):
        cfg = self.cfg
        avg_grad = self.grad_accum / self.grad_count.clamp_min(1.0)
        n_select = min(int(cfg.densify_percent * K), headroom)
        if n_select <= 0:
            return

        chosen = avg_grad.topk(n_select).indices
        big = self.scales_mm(model).max(dim=-1).values > cfg.split_scale_mm
        clone_idx = chosen[~big[chosen]]
        split_idx = chosen[big[chosen]]

        # A split replaces its parent, so the parent is dropped from the
        # survivors and appears twice at the end as its two children.
        keep = torch.ones(K, dtype=torch.bool, device=self.device)
        keep[split_idx] = False
        survivors = torch.nonzero(keep, as_tuple=True)[0]

        index = torch.cat([survivors, clone_idx, split_idx, split_idx])
        fresh = torch.zeros(len(index), dtype=torch.bool, device=self.device)
        fresh[len(survivors):] = True

        new = self.gather(index)

        if len(split_idx) > 0:
            lo = len(survivors) + len(clone_idx)
            child = slice(lo, lo + 2 * len(split_idx))
            new['log_s'][child] -= math.log(1.6)        # shrink, as in the paper
            std = torch.exp(new['log_s'][child])
            R = quat_to_rotmat(new['quat'][child])
            # Scatter the children inside the parent's ellipsoid, so they start
            # apart instead of exactly coincident.
            new['mu'][child] += torch.einsum('nij,nj->ni', R,
                                             torch.randn_like(std) * std)

        self.commit(new, index, fresh)

    @torch.no_grad()
    def _prune(self, model):
        """Delete primitives that contribute nothing, or that grew absurd.

        Runs after densification so newly created children are not removed on a
        weight they have not had a chance to update yet.
        """
        cfg = self.cfg
        w = torch.sigmoid(model.logit_w)
        s_mm = self.scales_mm(model)
        alive = (w > cfg.prune_weight) & (s_mm.max(dim=-1).values < 2 * cfg.max_scale_mm)

        if int(alive.sum()) < 64:            # never prune the set to nothing
            return
        if bool(alive.all()):
            return

        index = torch.nonzero(alive, as_tuple=True)[0]
        fresh = torch.zeros(len(index), dtype=torch.bool, device=self.device)
        self.commit(self.gather(index), index, fresh)
