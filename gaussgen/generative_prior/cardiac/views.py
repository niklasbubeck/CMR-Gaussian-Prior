"""Per-batch slice counts for training with a random number of conditioning slices.

Drawing the count per *sample* makes every batch pad to its largest draw, which with ~11 samples is almost always
the maximum: the image-token sequence stays at n_views x tokens-per-slice however few slices most samples use.
Here the count k is drawn once per *batch* and every sample in it conditions on k slices (fewer only when the
subject has fewer), padded to exactly k. So the DiT sequence is as long as the batch needs, and it takes one of
max_views - min_views + 1 shapes -- each compiled once (see `allow_recompiles`).

k is uniform over [min_views, max_views], drawn from (seed, epoch, step) only, so every DDP rank uses the same k
in the same step and no rank waits for another with a longer sequence.
"""

from __future__ import annotations

import numpy as np
import torch


class SliceCountBatchSampler(torch.utils.data.Sampler):
    """Yields batches of (dataset index, k): one random k per batch, shared by all ranks.

    Each rank takes its share of a per-epoch permutation (like DistributedSampler). The dataset's __getitem__
    accepts the (index, k) pair and returns k slices padded to k, with the mask marking the real ones.
    """

    def __init__(self, n: int, batch_size: int, min_views: int, max_views: int,
                 rank: int = 0, world: int = 1, seed: int = 0, drop_last: bool = True):
        if not 1 <= min_views <= max_views:
            raise ValueError(f'need 1 <= min_views <= max_views, got {min_views}, {max_views}')
        self.n, self.batch_size = n, batch_size
        self.min_views, self.max_views = min_views, max_views
        self.rank, self.world, self.seed, self.drop_last = rank, world, seed, drop_last
        self.epoch = 0

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def _mine(self) -> np.ndarray:
        order = np.random.default_rng((self.seed, self.epoch)).permutation(self.n)
        per_rank = self.n // self.world                    # equal shares: ranks step in lockstep
        return order[self.rank * per_rank:(self.rank + 1) * per_rank]

    def __len__(self) -> int:
        m = self.n // self.world
        return m // self.batch_size if self.drop_last else -(-m // self.batch_size)

    def __iter__(self):
        mine = self._mine()
        for step in range(len(self)):
            idx = mine[step * self.batch_size:(step + 1) * self.batch_size]
            k = int(np.random.default_rng((self.seed, self.epoch, step, 1)).integers(
                self.min_views, self.max_views + 1))
            yield [(int(i), k) for i in idx]


def allow_recompiles(n_shapes: int):
    """torch.compile keeps 8 compiled versions of a function by default and silently falls back to eager
    beyond that. One version per slice count, plus headroom for the other graph variants, must fit."""
    import torch._dynamo.config as dc
    need = n_shapes + 8
    for name in ('cache_size_limit', 'recompile_limit'):
        if hasattr(dc, name):
            setattr(dc, name, max(int(getattr(dc, name)), need))
    if hasattr(dc, 'accumulated_cache_size_limit'):
        dc.accumulated_cache_size_limit = max(int(dc.accumulated_cache_size_limit), 4 * need)
