"""
The interface both fitting strategies implement, plus the fiddly bookkeeping
they share.

Read the four hooks below and you know where a strategy can act. Everything
under "parameter surgery" is plumbing: when the number of primitives changes,
every per-primitive tensor has to be resized *and* the Adam optimiser state has
to be carried across, or the fit hiccups every time the set changes. That code
lives here so the two strategy files stay readable.

Where the hooks fire in the training loop (see `fit.StaticFitter.fit`):

    loss = compute_loss() + densifier.extra_loss(model)
    loss.backward()
    densifier.after_backward(model)      # gradients exist, parameters not yet moved
    optimiser.step()
    densifier.after_step(model)          # parameters have moved
    if iteration % interval == 0:
        densifier.update(model, iteration)   # add/remove/relocate primitives
"""

from __future__ import annotations

import torch

# Every per-primitive tensor. All of them must be resized together, or the next
# forward pass fails on a shape mismatch.
PER_PRIMITIVE = ('mu', 'log_s', 'quat', 'logit_w', 'feat')

# `commit` reads the optimiser's own param groups rather than this list, so a
# group the fit chose not to optimise is still resized correctly.
OPTIMISED = ('mu', 'log_s', 'quat', 'logit_w', 'feat')


class Densifier:
    """Base class. Subclasses override the hooks they need.

    A strategy is attached to a `StaticFitter` once, and thereafter reads the
    model and optimiser through `self.fitter`.
    """

    name = 'base'

    def __init__(self, cfg):
        self.cfg = cfg
        self.fitter = None

    def attach(self, fitter):
        self.fitter = fitter
        self.reset()
        return self

    # ------------------------------------------------------------- hooks --
    def reset(self):
        """Called on attach and after the primitive count changes."""

    def extra_loss(self, model):
        """Strategy-specific regularisers, added to the training loss."""
        return torch.zeros((), device=model.mu.device, dtype=model.mu.dtype)

    def after_backward(self, model):
        """Gradients are available; parameters have not moved yet."""

    def after_step(self, model):
        """Parameters have just been updated by the optimiser."""

    def update(self, model, iteration):
        """Periodic structural change: add, remove or relocate primitives."""

    def report(self) -> dict:
        return {'fitter': self.name}

    # -------------------------------------------------- parameter surgery --
    @property
    def device(self):
        return self.fitter.model.mu.device

    def param_names(self) -> list[str]:
        # Models may carry extra per-primitive state; ask rather than assume.
        # Falls back to the static five for anything that does not advertise.
        model = self.fitter.model
        get = getattr(model, 'per_primitive_names', None)
        return list(get()) if callable(get) else list(PER_PRIMITIVE)

    def gather(self, index: torch.Tensor) -> dict[str, torch.Tensor]:
        """Per-primitive tensors, re-indexed by `index`."""
        model = self.fitter.model
        return {n: getattr(model, n).data[index].clone() for n in self.param_names()}

    @torch.no_grad()
    def commit(self, new: dict, index: torch.Tensor, fresh: torch.Tensor):
        """Install resized parameters and carry the optimiser state across.

        Args:
            new:   name -> already-gathered tensor of the new size.
            index: (K',) indices into the *old* tensors that produced `new`.
            fresh: (K',) True where the entry is newly created rather than
                   carried over.

        Surviving primitives keep their Adam moments. Fresh ones are zeroed:
        a primitive split into two children that each inherit the parent's full
        momentum would double-count it.
        """
        model, opt = self.fitter.model, self.fitter.opt
        handled = set()

        for group in opt.param_groups:
            name = group.get('name')
            if name not in new:          # not a per-primitive group
                continue
            old_p = group['params'][0]
            state = opt.state.pop(old_p, None)
            new_p = torch.nn.Parameter(new[name])
            if state is not None:
                for key in ('exp_avg', 'exp_avg_sq'):
                    buf = state[key][index].clone()
                    buf[fresh] = 0.0
                    state[key] = buf
                opt.state[new_p] = state
            group['params'][0] = new_p
            setattr(model, name, new_p)
            handled.add(name)

        # Per-primitive tensors that are not optimised still have to match K.
        for name in self.param_names():
            if name not in handled:
                setattr(model, name, torch.nn.Parameter(new[name]))

        self.reset()

    @torch.no_grad()
    def zero_optimizer_state(self, mask: torch.Tensor):
        """Clear Adam moments for primitives that were overwritten in place.

        A relocated primitive is a *different* primitive occupying the same
        slot; carrying the previous occupant's momentum would fling it straight
        back toward where it came from.
        """
        names = set(self.param_names())
        for group in self.fitter.opt.param_groups:
            if group.get('name') not in names:      # shared, not per-primitive
                continue
            state = self.fitter.opt.state.get(group['params'][0], None)
            if state is None:
                continue
            for key in ('exp_avg', 'exp_avg_sq'):
                state[key][mask] = 0.0

    def lr_for(self, name: str) -> float:
        for group in self.fitter.opt.param_groups:
            if group['name'] == name:
                return float(group['lr'])
        return 0.0

    # ------------------------------------------------------------ helpers --
    @staticmethod
    def logit(p: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        """Inverse of sigmoid, for writing a target weight back into logit_w."""
        p = p.clamp(eps, 1.0 - eps)
        return torch.log(p / (1.0 - p))

    def scales_mm(self, model) -> torch.Tensor:
        return torch.exp(model.log_s) * self.cfg.length_scale_mm
