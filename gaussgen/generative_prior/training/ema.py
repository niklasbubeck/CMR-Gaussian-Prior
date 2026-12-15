"""Exponential moving average of the trainable weights.

Universal in diffusion training (DiT uses decay 0.9999; SD3 evaluates its EMA
weights; EDM2 builds post-hoc EMA on top of it) and absent here until now. With
a constant learning rate -- which these runs use -- the raw weights keep
jittering around the optimum indefinitely, and the EMA is what averages that
out.

Design choices:

* **Shadows trainable parameters only.** The conditioner wraps a frozen 86M
  DINOv2; a deepcopy-based EMA model would duplicate it for nothing. Frozen
  parameters and buffers are identical in both weight sets by construction.
* **Swap-in for evaluation** (`applied`), rather than a second model object.
  Evaluation runs on rank 0 while the other ranks block at the next
  all-reduce, so swapping rank 0's live weights in place and restoring them
  afterwards is invisible to training.
* **Warm-up** `decay_t = min(decay, (1 + n) / (10 + n))`: a run from scratch
  would otherwise spend the first ~10k steps dominated by the random init.
"""

from __future__ import annotations

import contextlib

import torch
import torch.nn as nn


class EMA:
    def __init__(self, modules: dict[str, nn.Module], decay: float = 0.9999,
                 warmup: bool = True):
        if not 0.0 < decay < 1.0:
            raise ValueError(f'EMA decay must be in (0, 1), got {decay}')
        self.decay, self.warmup = decay, warmup
        self.modules = modules
        self.shadow: dict[str, dict[str, torch.Tensor]] = {
            k: {n: p.detach().clone().float()
                for n, p in m.named_parameters() if p.requires_grad}
            for k, m in modules.items()}
        self.n_updates = 0

    def _params(self, key):
        return [(n, p) for n, p in self.modules[key].named_parameters()
                if p.requires_grad]

    def current_decay(self) -> float:
        if not self.warmup:
            return self.decay
        n = self.n_updates
        return min(self.decay, (1.0 + n) / (10.0 + n))

    @torch.no_grad()
    def update(self):
        d = self.current_decay()
        for k in self.modules:
            ps = self._params(k)
            sh = [self.shadow[k][n] for n, _ in ps]
            src = [p.detach().float() for _, p in ps]
            # shadow <- d * shadow + (1 - d) * param, as one fused op per list
            torch._foreach_lerp_(sh, src, 1.0 - d)
        self.n_updates += 1

    @contextlib.contextmanager
    def applied(self):
        """Temporarily load the EMA weights into the live modules."""
        stash = {}
        with torch.no_grad():
            for k in self.modules:
                for n, p in self._params(k):
                    stash[(k, n)] = p.detach().clone()
                    p.copy_(self.shadow[k][n].to(p.dtype))
        try:
            yield
        finally:
            with torch.no_grad():
                for k in self.modules:
                    for n, p in self._params(k):
                        p.copy_(stash[(k, n)])

    def state_dict(self) -> dict:
        return {'decay': self.decay, 'n_updates': self.n_updates,
                'shadow': {k: {n: t.cpu() for n, t in v.items()}
                           for k, v in self.shadow.items()}}

    def load_state_dict(self, sd: dict):
        self.n_updates = int(sd.get('n_updates', 0))
        for k, v in sd['shadow'].items():
            if k not in self.shadow:
                continue
            for n, t in v.items():
                if n in self.shadow[k]:
                    self.shadow[k][n].copy_(t.to(self.shadow[k][n].device))

    def full_state_dict(self, key: str) -> dict:
        """The module's state_dict with EMA values substituted, for loading
        into a fresh model at evaluation time without this class."""
        sd = {n: t.clone() for n, t in self.modules[key].state_dict().items()}
        for n, t in self.shadow[key].items():
            if n in sd:
                sd[n] = t.to(sd[n].dtype).cpu()
        return sd
