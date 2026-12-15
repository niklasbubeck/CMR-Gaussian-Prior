"""
Held-out SAX slices: which acquired slices a method may fit and which it is scored on, and the linear-interpolation
reference those held-out slices are compared against (both as gaussgen's legacy keep8 protocol defined them; the evaluation protocol is now every2).

Protocols (Holdout(spec); spec is case-insensitive):
  none / 0      every slice is fitted, nothing is held out
  keep<N>       N slices spread evenly over the stack are kept -- round(linspace(0, S - 1, N)), deduplicated -- and the
                rest are held out (gaussgen's legacy LMDB protocol was keep8; a stack of <= N slices holds nothing out)
  every<K> / K  slices k with k % K == K // 2 are held out (the implicit baselines' --holdout-every K; K = 2 holds out
                every other slice, 1 holds out everything): 1 slice in every K held out
  stride<K>     every K-th slice is kept, the other K - 1 of every K held out: k kept iff k % K == o, offset
                o = ((S - 1) % K) // 2 for a stack of S slices. The (S - 1) % K slices beyond the last full stride
                step are split over both ends of the stack, the larger half at the end (the highest slice indices):
                e.g. stride3 of 9 slices keeps 1, 4, 7 (0 and 8 held out, extrapolated), stride4 of 12 keeps 1, 5, 9
                (0 | 10, 11), stride4 of 10 keeps 0, 4, 8 (- | 9). stride2 holds out the same slices as every2 (o is
                always 0); stride1 is none

linear(stack, kept, held) is the reference prediction of a held-out slice h: the linear interpolation between its
nearest kept neighbours below and above (weights by slice index), or a copy of the nearest kept slice beyond the kept
range -- what a method has to beat to show it learned anything between the slices.
"""
from __future__ import annotations

import re

import numpy as np

_SPEC = re.compile(r"^(?:none|(keep|every|stride)?(\d+))$")


class Holdout:
    """A held-out-slice protocol (module docstring). Canonical form (`value`): 0 for none, the int K for every<K>
    (the implicit baselines' legacy --holdout-every value, so stored configurations stay comparable) and the strings
    'keep<N>' / 'stride<K>' for keep<N> / stride<K>. Calling it with a slice index, hold(k), is the legacy every<K>
    predicate; keep<N> and stride<K> depend on the stack size, so use held(n_slices) / is_held(k, n_slices) there."""

    def __init__(self, spec=0):
        if isinstance(spec, Holdout):
            self.kind, self.n = spec.kind, spec.n
            return
        s = "none" if spec is None else str(spec).strip().lower()
        m = _SPEC.match(s)
        if not m:
            raise ValueError(f"hold-out protocol {spec!r}: use none, keep<N> (e.g. keep8), every<K> / K or stride<K>")
        kind, n = (m.group(1) or "every", int(m.group(2))) if m.group(2) else ("none", 0)
        if s == "0" or (kind == "stride" and n == 1):    # 0: none; stride1 keeps every slice
            kind, n = "none", 0
        elif kind != "none" and n < 1:
            raise ValueError(f"hold-out protocol {spec!r}: N, K must be >= 1")
        self.kind, self.n = kind, n

    # ---------------------------------------------------------------------------------------------------- identity
    @property
    def value(self):
        """0, K (every<K>), 'keep<N>' or 'stride<K>': what the run configurations store."""
        return {"none": 0, "every": self.n, "keep": f"keep{self.n}", "stride": f"stride{self.n}"}[self.kind]

    @property
    def spec(self) -> str:
        return {"none": "none", "every": f"every{self.n}", "keep": f"keep{self.n}", "stride": f"stride{self.n}"}[
            self.kind]

    def __bool__(self) -> bool:
        return self.kind != "none"

    def __eq__(self, other) -> bool:
        try:
            return self.spec == Holdout(other).spec
        except ValueError:
            return False

    def __hash__(self):
        return hash(self.spec)

    def __repr__(self) -> str:
        return f"Holdout({self.spec!r})"

    def describe(self) -> str:
        return {"none": "no held-out slices",
                "every": f"SAX slices k % {self.n} == {self.n // 2} held out",
                "keep": f"{self.n} SAX slices kept (evenly spread, as gaussgen's keep{self.n}), the rest held out",
                "stride": f"1 SAX slice in every {self.n} kept, the other {self.n - 1} held out (offset "
                          f"((S - 1) % {self.n}) // 2: the leftover slices split over both ends, the larger half at "
                          f"the end)"}[self.kind]

    # ---------------------------------------------------------------------------------------------------- slices
    def kept(self, n_slices: int) -> list[int]:
        return [k for k in range(int(n_slices)) if not self.is_held(k, n_slices)]

    def stride_offset(self, n_slices: int) -> int:
        """stride<K>: the first kept slice, ((S - 1) % K) // 2 -- of the (S - 1) % K slices that do not fill a
        stride step, the smaller half goes before the first kept slice and the larger half after the last one."""
        return ((int(n_slices) - 1) % self.n) // 2 if self.kind == "stride" and n_slices > 0 else 0

    def held(self, n_slices: int) -> list[int]:
        n_slices = int(n_slices)
        if self.kind == "none":
            return []
        if self.kind == "every":
            return [k for k in range(n_slices) if self(k)]
        if self.kind == "stride":
            o = self.stride_offset(n_slices)
            return [k for k in range(n_slices) if (k - o) % self.n != 0]
        keep = set(np.linspace(0, n_slices - 1, self.n).round().astype(int).tolist()) if n_slices else set()
        return [k for k in range(n_slices) if k not in keep]

    def is_held(self, k: int, n_slices: int) -> bool:
        if self.kind in ("none", "every"):
            return self(k)
        return int(k) in self.held(n_slices)

    def __call__(self, k: int) -> bool:
        """Legacy predicate on the slice index alone (every<K> / none)."""
        if self.kind in ("keep", "stride"):
            raise TypeError(f"{self.spec} depends on the stack size: use is_held(k, n_slices) / held(n_slices) (and "
                            f"VoxelSampler(holdout=...) instead of a keep_slice predicate)")
        return self.kind == "every" and k % self.n == self.n // 2


def parse(spec) -> Holdout:
    return Holdout(spec)


def cli_value(spec):
    """argparse type of --holdout: the canonical value (0, K, 'keep<N>' or 'stride<K>')."""
    try:
        return Holdout(spec).value
    except ValueError as e:
        import argparse
        raise argparse.ArgumentTypeError(str(e)) from None


def add_holdout_args(g, default=0, inherit_note: str = "") -> None:
    """--holdout (none | keep<N> | every<K> | K | stride<K>) and its legacy alias --holdout-every K, both into
    args.holdout_every (the canonical value, Holdout.value)."""
    g.add_argument("--holdout", "--holdout-every", dest="holdout_every", type=cli_value, default=default,
                   metavar="SPEC",
                   help="Held-out SAX slices, never fitted and scored separately (plus the linear interpolation "
                        "between the kept neighbours as reference): none, keep<N> (N evenly spread slices kept, the "
                        "rest held out), every<K> or K (slices k %% K == K // 2 held out; the evaluation protocol is "
                        "every2), stride<K> (every K-th slice kept, K - 1 of every K held out; the leftover slices "
                        "split over both ends of the stack, the larger half at the end). "
                        f"{inherit_note}Default: %(default)s")


# ------------------------------------------------------------------------------------------------------- reference
def interpolation_weights(h: int, kept) -> tuple[int, int, float]:
    """(a, b, w): held-out slice h as (1 - w) * slice a + w * slice b from its nearest kept neighbours; beyond the
    kept range a = b = the nearest kept slice (w = 0)."""
    kept = np.asarray(sorted(kept))
    lo, hi = kept[kept < h], kept[kept > h]
    if len(lo) and len(hi):
        a, b = int(lo[-1]), int(hi[0])
        return a, b, (h - a) / (b - a)
    k = int(lo[-1] if len(lo) else hi[0])
    return k, k, 0.0


def linear(stack, kept, held, axis: int = -1) -> dict:
    """{h: interpolated slice} for every held-out slice h, from `stack` (numpy array or torch tensor) whose `axis` is
    the slice index (gaussgen: (H, W, S), axis -1; the implicit baselines: (S, ...), axis 0)."""
    def pick(k):                                          # torch: select(axis, k); numpy: take(k, axis)
        return stack.select(axis, k) if hasattr(stack, "select") else np.take(stack, k, axis)

    out = {}
    for h in held:
        a, b, w = interpolation_weights(h, kept)
        out[h] = (1 - w) * pick(a) + w * pick(b)
    return out
