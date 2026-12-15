"""
Two ways to decide *where the primitives go* during fitting.

Everything else about training is identical -- same loss, same renderer, same
optimiser. These strategies differ only in how the primitive set is
restructured as the fit proceeds. Pick with `--fitter`.

┌──────────────────┬──────────────────────────────┬──────────────────────────────┐
│                  │ heuristic  (3DGS)            │ mcmc  (3DGS-MCMC)            │
├──────────────────┼──────────────────────────────┼──────────────────────────────┤
│ paper            │ Kerbl et al. 2023            │ Kheradmand et al. 2024       │
│ view of fitting  │ optimisation -> one answer   │ sampling -> a draw from p(θ) │
│ how detail is    │ clone small / split large    │ relocate *dead* primitives   │
│   added          │ primitives with high grad    │ onto useful ones             │
│ how waste is     │ prune when weight < thresh   │ opacity regulariser drives   │
│   removed        │ (a hard delete)              │ it to 0, then it is reused   │
│ exploration      │ (none -- relies on grads)    │ SGLD noise on positions      │
│ final count      │ emerges from thresholds      │ grows to `cap_max` and stops │
│ tuning           │ threshold-sensitive          │ 3 stable hyperparameters     │
└──────────────────┴──────────────────────────────┴──────────────────────────────┘

Which to use
------------
`heuristic` is the familiar baseline and is fine when a fit is the end product.

`mcmc` is the one to use when fits become *training targets* for the generative
model. Two reasons, in order of importance:

  1. You get the primitive count you asked for. `heuristic` produced 8256-8739
     primitives across 16 subjects at a nominal budget of 8000 -- variation
     driven by threshold timing, not anatomy. Flow matching interpolates between
     arrays of identical shape, so a varying count is not merely untidy.
  2. Fits come out more alike across subjects, so the generative model spends
     its capacity on anatomy instead of on quirks of the fitting procedure.

The interface both implement is in `base.Densifier` -- four hooks called at
fixed points in the training loop. Read that file first; it is short.
"""

from .base import Densifier
from .heuristic import HeuristicDensifier
from .mcmc import MCMCDensifier

FITTERS = {
    'heuristic': HeuristicDensifier,
    'mcmc': MCMCDensifier,
    'none': None,          # fit a fixed primitive set, no restructuring at all
}


def build_densifier(name: str, cfg):
    """`--fitter <name>` -> a Densifier, or None to disable restructuring."""
    if name not in FITTERS:
        raise ValueError(f'unknown fitter {name!r}; choose from {sorted(FITTERS)}')
    cls = FITTERS[name]
    return None if cls is None else cls(cfg)


__all__ = ['Densifier', 'HeuristicDensifier', 'MCMCDensifier',
           'FITTERS', 'build_densifier']
