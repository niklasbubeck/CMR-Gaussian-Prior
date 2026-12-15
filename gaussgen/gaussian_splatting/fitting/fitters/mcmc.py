"""
Densification as MCMC sampling (Kheradmand et al. 2024, arXiv:2404.09591).

The shift in viewpoint
----------------------
Ordinary fitting *minimises* a loss and returns one answer. Define instead

    p(theta)  proportional to  exp(-L(theta))

so low loss means high probability, and treat the primitive set as a *sample*
drawn from p rather than as the single best answer. This is the honest framing
for 3DGS, because the problem is badly under-determined -- many very different
primitive sets explain the same data equally well. Optimisation picks one of
them, and which one depends on initialisation and on when thresholds happened to
fire. That is exactly the arbitrariness this file removes.

How to sample instead of optimise
---------------------------------
Langevin dynamics. Gradient descent is

    theta <- theta - eps * grad L

and Stochastic Gradient Langevin Dynamics is the same thing plus noise

    theta <- theta - eps * grad L + sqrt(2 eps) * noise

That single term changes the behaviour: instead of settling into a minimum and
stopping, the iterate keeps wandering, and the time it spends near any theta
converges to p(theta). The gradient pulls downhill, the noise spreads out, and
their balance *is* the distribution.

Why the moves are principled
----------------------------
In MCMC you may not arbitrarily edit the state -- a move has to be a valid
transition or the chain stops targeting p. 3DGS's clone/split/prune are
arbitrary edits, which is why they need thresholds that do not transfer.

Since p is proportional to exp(-L) and L depends on the rendered output,
**preserving the render preserves the probability**. So a legitimate move is one
that rearranges primitives while leaving the rendered image unchanged.

The correction, and why ours is simpler than the paper's
--------------------------------------------------------
The paper works with alpha compositing, where replacing one Gaussian of opacity
o by N coincident copies requires solving 1 - (1 - o')^N = o for o', plus a
scale correction; they evaluate it in a CUDA kernel (`compute_relocation_cuda`).

Our renderer is a *normalised* mixture (Nadaraya-Watson, see `render.py`):

    out = sum_k w_k g_k f_k  /  sum_k w_k g_k

Replace primitive j by N coincident copies, each with weight w'. They contribute
N w' g f to the numerator and N w' g to the denominator. The output is unchanged
exactly when N w' = w, that is

    w' = w / N

Exact, in closed form, and with **no scale correction at all** -- the kernel g is
untouched because position and covariance are copied verbatim. Normalisation is
what buys this: only the relative weights matter, so N copies at weight w/N are
indistinguishable from one at weight w.

Three moves
-----------
  noise      SGLD perturbation of positions, gated so that only near-dead
             primitives move much. Confident ones stay put.
  relocate   dead primitives (weight below `dead_weight`) are moved onto live
             ones sampled in proportion to weight, with the w/N correction.
             Waste is recycled rather than deleted.
  grow       the set expands by 5% per round until it reaches `cap_max`,
             then stops. This is what makes the final count something you set
             rather than something that emerges.

Plus two regularisers from the paper: `opacity_reg` drives unused primitives
toward zero weight so they become available for relocation, and `scale_reg`
discourages primitives from growing to cover their errors.
"""

from __future__ import annotations

import torch

from .base import Densifier


class MCMCDensifier(Densifier):
    name = 'mcmc'

    def reset(self):
        self.n_relocated = 0
        self.n_added = 0

    # -------------------------------------------------------- regularisers --
    def extra_loss(self, model):
        """L1 on weight and scale.

        The weight term is the load-bearing one: it actively pushes useless
        primitives toward zero so `relocate` has something to recycle. Without
        it the set stagnates, because nothing ever becomes 'dead'.
        """
        w = torch.sigmoid(model.logit_w)
        s = torch.exp(model.log_s)
        return self.cfg.opacity_reg * w.abs().mean() + self.cfg.scale_reg * s.abs().mean()

    # --------------------------------------------------------------- noise --
    @torch.no_grad()
    def after_step(self, model):
        """The SGLD term -- the one line that turns descent into sampling.

        Two shaping choices, both from the reference implementation:

        * The noise is gated by weight. `noise_k=100`, `noise_w0=0.005` makes
          the gate ~1 below weight 0.005 and ~0 above it, so only near-dead
          primitives explore while converged ones are left alone.
        * The noise is pushed through the covariance, so a primitive wanders
          further along its own long axis than across it. Exploration follows
          the shape the primitive has already found.
        """
        cfg = self.cfg
        w = torch.sigmoid(model.logit_w)
        gate = torch.sigmoid(-cfg.noise_k * (w - cfg.noise_w0))       # (K,)

        Sigma = model.covariance()                          # (K, 3, 3)
        eta = torch.randn_like(model.mu) * gate[:, None] \
            * cfg.noise_lr * self.lr_for('mu')
        model.mu.data += torch.bmm(Sigma, eta.unsqueeze(-1)).squeeze(-1)

    # ------------------------------------------------------------- update --
    @torch.no_grad()
    def update(self, model, iteration):
        self.n_relocated = self._relocate(model)
        self.n_added = self._grow(model)

    # ----------------------------------------------------------- relocate --
    @torch.no_grad()
    def _relocate(self, model) -> int:
        """Move dead primitives onto live ones, preserving the render."""
        cfg = self.cfg
        w = torch.sigmoid(model.logit_w)
        dead = w < cfg.dead_weight
        n_dead = int(dead.sum())
        if n_dead == 0 or int((~dead).sum()) == 0:
            return 0

        dead_idx = torch.nonzero(dead, as_tuple=True)[0]
        alive_idx = torch.nonzero(~dead, as_tuple=True)[0]

        # Sample destinations in proportion to weight: primitives carrying more
        # of the reconstruction are the ones worth reinforcing.
        picks = torch.multinomial(w[alive_idx], n_dead, replacement=True)
        targets = alive_idx[picks]

        # A dead primitive becomes a copy of its target, in every parameter.
        for name in self.param_names():
            p = getattr(model, name)
            p.data[dead_idx] = p.data[targets]

        # w / N correction. A target chosen n times now exists n+1 times over
        # (itself plus n copies), so every one of them takes weight w/(n+1).
        counts = torch.bincount(targets, minlength=model.mu.shape[0]).to(w.dtype)
        n_total = counts + 1.0
        w_new = w / n_total.clamp_min(1.0)
        model.logit_w.data[targets] = self.logit(w_new[targets])
        model.logit_w.data[dead_idx] = self.logit(w_new[targets])

        # The relocated slots hold different primitives now.
        self.zero_optimizer_state(dead_idx)
        return n_dead

    # --------------------------------------------------------------- grow --
    @torch.no_grad()
    def _grow(self, model) -> int:
        """Expand toward `cap_max`, 5% per round, then stop.

        Same duplication-with-correction as `_relocate`, but appending instead
        of overwriting. This is the mechanism that makes the primitive count a
        setting rather than an outcome.
        """
        cfg = self.cfg
        K = model.mu.shape[0]
        target = min(cfg.cap_max, int(cfg.growth_rate * K))
        n_new = max(0, target - K)
        if n_new == 0:
            return 0

        w = torch.sigmoid(model.logit_w)
        picks = torch.multinomial(w, n_new, replacement=True)

        index = torch.cat([torch.arange(K, device=self.device), picks])
        fresh = torch.zeros(len(index), dtype=torch.bool, device=self.device)
        fresh[K:] = True
        new = self.gather(index)

        counts = torch.bincount(picks, minlength=K).to(w.dtype)
        n_total = counts + 1.0
        w_new = w / n_total.clamp_min(1.0)
        new_logit = self.logit(w_new)
        new['logit_w'][:K] = new_logit
        new['logit_w'][K:] = new_logit[picks]

        self.commit(new, index, fresh)
        return n_new

    def report(self) -> dict:
        return {'fitter': self.name, 'relocated_last': self.n_relocated,
                'added_last': self.n_added}
