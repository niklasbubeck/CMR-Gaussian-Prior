"""
Random voxel batches of a SaxSet, the training / fitting input of every pipeline.

A batch is S subjects x P acquired voxels: per subject, P draws uniform over its sampleable (slice, region pixel,
frame) triples -- the region pixels of the kept slices (keep_slice: hold-outs excluded) at the loaded frames -- so
every voxel of a subject is equally likely and every subject contributes P voxels. For each voxel the network input is
computed on the fly: the pixel's world position (the subject's affine), plus the PSF's K Monte Carlo offsets
(shared/psf.py; K = 1 without a PSF), normalised (shared/coords.py), with the cardiac phase t = original frame / T.

  next() -> (subj (S,) long, x (S, P * K, 4) float32, y (S, P) float32 in [0, 1])

subj are indices into the SaxSet; x is ordered pixel-major (the K samples of a pixel
are adjacent), so shared.psf.observe(pred, K) turns predictions (S, P * K) into (S, P).

Subjects per batch: all of them (subjects_per_batch <= 0 or >= their number), in epoch order (each subject once per
epoch, a seeded permutation per epoch; ceil(n / B) steps per epoch, the last batch smaller), or a seeded random subset
per step. Every batch is a function of (seed, step) only, so a resumed run (start_step) draws exactly the batches it
would have drawn. Draws run on the data's device; with the data in host RAM and training on the GPU, the next batch is
prepared on a background thread while the current step runs.
"""
import math
from concurrent.futures import ThreadPoolExecutor

import torch

from .coords import CoordNorm
from cardiac_eval.psf import PSF


def _seed(*parts: int) -> int:
    h = 0x5EED
    for p in parts:
        h = (h * 1_000_003 + int(p) + 0x9E3779B9) % (2 ** 62)
    return h


class VoxelSampler:
    def __init__(self, sax, subjects_per_batch: int, points: int, *, psf: PSF, norm: CoordNorm, device,
                 seed: int = 0, epoch_order: bool = False, keep_slice=None, subjects=None, start_step: int = 0,
                 holdout=None):
        """sax: a SaxSet; points: voxels per subject per batch; keep_slice: predicate on the slice index (None: all
        slices); holdout: a hold-out protocol (cardiac_eval.holdout spec / Holdout) whose held-out slices -- per
        subject, by its stack size (keep<N>, stride<K>) -- are never drawn, instead of keep_slice; subjects: SaxSet indices to
        draw from (None: all)."""
        if holdout is not None:
            from cardiac_eval.holdout import Holdout
            holdout = Holdout(holdout)
            keep_slice = None if not holdout else holdout
        self.sax, self.psf, self.norm = sax, psf, norm
        self.device, self.seed, self.epoch_order, self.P = torch.device(device), seed, epoch_order, int(points)
        if self.P < 1:
            raise ValueError("points per subject must be >= 1")
        self.subset = torch.arange(len(sax)) if subjects is None else torch.as_tensor(list(subjects), dtype=torch.long)
        n = len(self.subset)
        self.B = n if subjects_per_batch <= 0 else min(subjects_per_batch, n)
        self.steps_per_epoch = math.ceil(n / self.B)
        dev = sax.device
        counts = sax.row_off[1:] - sax.row_off[:-1]
        if keep_slice is None:
            self.rows_ij, self.rows_k, self.off, self.count = sax.rows_ij, sax.rows_k, sax.row_off[:-1], counts
        else:                                             # a compact table of the kept slices' region pixels
            s_max = int(sax.dims[:, 0].max())
            row_subj = torch.repeat_interleave(torch.arange(len(sax), device=dev, dtype=torch.int32), counts)
            if holdout is not None:                       # per subject: (subject, slice) -> kept
                keep = torch.ones(len(sax), s_max, dtype=torch.bool, device=dev)
                for si in range(len(sax)):
                    held = holdout.held(int(sax.dims[si, 0]))
                    if held:
                        keep[si, held] = False
                sel = keep[row_subj.long(), sax.rows_k.long()]
            else:
                keep = torch.tensor([bool(keep_slice(k)) for k in range(s_max)], device=dev)
                sel = keep[sax.rows_k.long()]
            self.rows_ij, self.rows_k = sax.rows_ij[sel], sax.rows_k[sel]
            self.count = torch.bincount(row_subj[sel], minlength=len(sax))
            self.off = torch.cumsum(self.count, 0) - self.count
            del row_subj, sel
        if bool((self.count[self.subset.to(dev)] == 0).any()):
            raise ValueError("a subject has no sampleable pixels (every slice held out?)")
        self.n_voxels = int((self.count.cpu() * sax.dims[:, 1].cpu())[self.subset].sum())
        self.step = int(start_step)
        self._perm, self._perm_epoch = None, None
        self._ex = ThreadPoolExecutor(1) if dev.type == "cpu" and self.device.type == "cuda" else None
        self._pending = None

    # ------------------------------------------------------------------------------------------ subjects
    def subjects_at(self, step: int) -> torch.Tensor:
        n = len(self.subset)
        if self.B >= n:
            return self.subset
        if self.epoch_order:
            e, pos = divmod(step, self.steps_per_epoch)
            if self._perm_epoch != e:
                self._perm = torch.randperm(n, generator=torch.Generator().manual_seed(_seed(self.seed, e, 2)))
                self._perm_epoch = e
            return self.subset[self._perm[pos * self.B:(pos + 1) * self.B]]
        g = torch.Generator().manual_seed(_seed(self.seed, step, 3))
        return self.subset[torch.randperm(n, generator=g)[:self.B]]

    # --------------------------------------------------------------------------------------------- draws
    @torch.no_grad()
    def batch(self, step: int):
        """The batch of `step` (see the module docstring)."""
        sax, dev = self.sax, self.sax.device
        subj = self.subjects_at(step).to(dev)
        S, P = len(subj), self.P
        g = torch.Generator(device=dev)
        g.manual_seed(_seed(self.seed, step, 1))
        cnt, off = self.count[subj][:, None], self.off[subj][:, None]
        r = off + torch.minimum((torch.rand(S, P, generator=g, device=dev, dtype=torch.float64) * cnt).long(), cnt - 1)
        k = self.rows_k[r].long()
        ij = self.rows_ij[r].long()
        i, j = ij[..., 0], ij[..., 1]
        dims = sax.dims[subj]                                             # S, F, X, Y per subject
        F = dims[:, 1:2]
        f = torch.minimum((torch.rand(S, P, generator=g, device=dev) * F).long(), F - 1)
        idx = sax.img_off[subj][:, None] + ((k * F + f) * dims[:, 2:3] + i) * dims[:, 3:4] + j
        y = sax.images[idx].float() / 255.0
        pts = sax.world_points(subj.repeat_interleave(P), torch.stack([i, j, k], -1).view(-1, 3), self.psf, g)
        K = pts.shape[1]
        t = (f * sax.stride[subj][:, None]).float() / sax.T[subj][:, None]
        x = self.norm(pts.view(S, P, K, 3), t[:, :, None].expand(S, P, K)).view(S, P * K, 4)
        if dev != self.device:
            if dev.type == "cpu" and self.device.type == "cuda":
                subj, x, y = (v.pin_memory().to(self.device, non_blocking=True) for v in (subj, x, y))
            else:
                subj, x, y = (v.to(self.device) for v in (subj, x, y))
        return subj, x, y

    def next(self):
        if self._ex is None:
            out = self.batch(self.step)
        else:
            fut = self._pending if self._pending is not None else self._ex.submit(self.batch, self.step)
            self._pending = self._ex.submit(self.batch, self.step + 1)
            out = fut.result()
        self.step += 1
        return out

    def close(self) -> None:
        if self._ex is not None:
            self._ex.shutdown(wait=True)
            self._ex = self._pending = None
