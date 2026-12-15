"""
LMDB-backed cardiac dataset, for the LRZ mirror.

Why this exists
---------------
The paper-side `CardiacSparseDataset` reads a `frg_dataset/` layout with one
`.npz` per subject (12 static channels + cardiac frame + affine) alongside
per-subject `sa_ED_cropped.nii.gz` files. That layout is not on LRZ; what is
here is the packed bf16 LMDB of dynamic Gaussians (46,111 subjects x 16384
primitives x 84 channels) and one `processed_seg_allax.npz` per subject with
SAX + LAX + segmentations.

This dataset presents the same *interface* as `CardiacSparseDataset` -- same
`__getitem__` dict keys, same `mean`/`std`/`n_channels`/`denormalise`/`ids`
-- while sourcing:

* **Targets**  from the LMDB, sliced to the first 12 *static* channels (the
  Fourier temporal coefficients are dropped: "static mode").
* **Conditioning**  from `processed_seg_allax.npz`, taking the ED phase
  (LV-argmax across the 50 cine frames) of the 9-slice SAX stack.
* **Cardiac frame**  a lightweight, per-subject estimate from `seg_sax`:
  origin at the myocardial centroid, `length_scale_mm` fixed at 60, rotation
  identity. The geometry channels this produces are shape-compatible with
  the TUM setup but not numerically identical -- for the LRZ pipeline the
  primitives were fit in a different frame, so absolute geometry alignment
  cannot be recovered without the original per-subject metadata.

Nothing about the model, optimiser, or loss changes; this is a drop-in data
source.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import OrderedDict
from pathlib import Path

import lmdb
import numpy as np
import torch

from .data import slice_geometry

# Semantic label channels: background, LV blood pool, LV myocardium, RV blood
# pool -- the UKBB segmentation classes.
N_LABELS = 4
from ...gaussian_splatting.data.frame import fit_cardiac_frame


# --------------------------------------------------------------------------- #
# UKBB voxel geometry: the processed_seg_allax.npz files are already 128x128
# with in-plane 1.83 mm and 9 SAX slices at 10 mm spacing.
# --------------------------------------------------------------------------- #
IN_PLANE_MM = 1.83
THROUGH_PLANE_MM = 10.0
DEFAULT_LENGTH_SCALE_MM = 60.0
STATIC_CHANNELS = 12                     # mu(3) + log_s(3) + quat(4) + w(1) + I(1)
SEG_LV, SEG_MYO, SEG_RV = 1, 2, 3


def _canonical_affine(shape2d: tuple[int, int]) -> np.ndarray:
    """A synthetic 4x4 affine for the processed SAX stack.

    The raw NIfTI affine is not shipped with the LRZ NPZs; using a canonical
    voxel-size affine gives `slice_geometry` a well-formed input at the right
    units. Consequences: the geometry channels the model sees are consistent
    across subjects (same voxel size, same origin convention) but do not align
    with whatever frame the LMDB targets were fit in. For the flow-matching
    training loss this is not fatal -- the model still learns the joint -- but
    downstream metric probes will not be interpretable until a proper frame is
    supplied.
    """
    aff = np.eye(4, dtype=np.float64)
    aff[0, 0] = IN_PLANE_MM
    aff[1, 1] = IN_PLANE_MM
    aff[2, 2] = THROUGH_PLANE_MM
    return aff


def hash_split(ids: list[str], val_frac: float = 0.05, test_frac: float = 0.05,
               salt: str = 'gaussgen-lrz-v1') -> dict[str, list[str]]:
    """Deterministic subject-level split.

    `train`/`val`/`test` are chosen by a stable hash so the split is
    reproducible from the manifest alone and does not depend on iteration
    order. `salt` freezes it against future manifest changes.
    """
    train, val, test = [], [], []
    for sid in ids:
        h = hashlib.md5(f'{salt}:{sid}'.encode()).digest()
        u = int.from_bytes(h[:8], 'big') / (1 << 64)
        if u < val_frac:
            val.append(sid)
        elif u < val_frac + test_frac:
            test.append(sid)
        else:
            train.append(sid)
    return {'train': train, 'val': val, 'test': test}


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #

# One read-only handle per (file, process). py-lmdb refuses to open the same
# environment twice in a process, and train/val/test datasets share their
# stores: the first dataset to read (e.g. computing stats in the main process)
# would make every later one fail with "already open".
#
# Forked DataLoader workers inherit the parent's handles AND py-lmdb's record
# that those files are open, so a child can neither open its own (refused) nor
# should it use the parent's (LMDB forbids using an env across fork). The
# at-fork hook closes the inherited handles in the child -- which clears that
# record and leaves the parent untouched (verified) -- and the child then opens
# its own on first use. Caught by the first 2-GPU smoke test on 2026-10-06.
_ENVS: dict[tuple[str, int], 'lmdb.Environment'] = {}


def _close_inherited_envs():
    for env in _ENVS.values():
        try:
            env.close()
        except Exception:                                        # noqa: BLE001
            pass
    _ENVS.clear()


if hasattr(os, "register_at_fork"):                      # not on Windows (no fork there)
    os.register_at_fork(after_in_child=_close_inherited_envs)


def _shared_env(path, max_readers: int = 1024):
    key = (str(Path(path).resolve()), os.getpid())
    env = _ENVS.get(key)
    if env is None:
        env = lmdb.open(str(path), readonly=True, lock=False, readahead=False,
                        subdir=Path(path).is_dir(), max_readers=max_readers)
        _ENVS[key] = env
    return env


class CardiacLMDBDataset(torch.utils.data.Dataset):
    """LMDB targets + per-subject NPZ conditioning."""


    def __init__(self, lmdb_path: str | Path, mri_root: str | Path,
                 splits_json: str | Path, split: str = 'train',
                 n_views: int = 8, image_size: int = 224, seed: int = 0,
                 stats: tuple[torch.Tensor, torch.Tensor] | None = None,
                 static_channels: int = STATIC_CHANNELS,
                 length_scale_mm: float = DEFAULT_LENGTH_SCALE_MM,
                 random_views: bool = False, min_views: int = 1,
                 stats_subjects: int = 512,
                 stats_cache: str | Path | None = None,
                 max_cache_subjects: int = 256,
                 frames_root: str | Path | None = None,
                 need_geometry: bool = True,
                 valid_ids_file: str | Path | None = None,
                 semantic_lmdb: str | Path | None = None,
                 semantic_dims: int = 0,
                 semantic_labels: bool = False,
                 semantic_stats: str | Path | None = None,
                 semantic_stats_subjects: int = 256,
                 ed_lmdb: str | Path | None = None,
                 allow_phase_mismatch: bool = False,
                 held_views: int = 0,
                 phase_frame: int | None = None,
                 n_frames: int = 50):
        self.lmdb_path = str(lmdb_path)
        # Per-Gaussian semantic channels. All off by
        # default: with semantic_dims=0 and semantic_labels=False nothing below
        # runs and every sample is exactly what it was before.
        self.semantic_lmdb = str(semantic_lmdb) if semantic_lmdb else None
        self.semantic_dims = int(semantic_dims)
        self.semantic_labels = bool(semantic_labels)
        self.n_semantic = (N_LABELS if self.semantic_labels else 0) + self.semantic_dims
        if self.n_semantic and not self.semantic_lmdb:
            raise ValueError('semantic channels requested but no semantic_lmdb given')
        self._sem_env = None
        self._sem_index = None
        self.mri_root = Path(mri_root)
        # Per-subject `{R, origin, affine, length_scale_mm, volume_shape}` npz.
        # This is the segmentation-free frame the LMDB primitives were fit in
        # (R=identity, origin=volume-centre world mm, affine=real SAX affine).
        # When absent we fall back to the canonical affine + a segmentation-fit
        # frame, which is only approximate.
        self.frames_root = Path(frames_root) if frames_root else None
        # Packed ED short-axis frames. Reading
        # ~295 KB from here replaces decoding 59 MB of cine frames per sample.
        # The store sits beside the Gaussian LMDBs in `<datasets>/ukbb/`. That
        # is two levels above the old `cardiac_mri/data` mri_root and one above
        # the current `cardiac_mri` layout (the shared dataset dropped its
        # `data/` level on 2026-10-03), so look in both. Missing it is silent
        # and expensive -- every sample falls back to decoding the full NPZ,
        # ~28x slower -- hence the explicit search rather than one guess.
        self._ed_path = None
        if ed_lmdb is not None:
            if not Path(ed_lmdb).exists():
                raise FileNotFoundError(f'ed_lmdb {ed_lmdb} not found')
            self._ed_path = str(ed_lmdb)
        else:
            for up in (Path(self.mri_root).parent.parent, Path(self.mri_root).parent):
                if (up / 'ukbb_sax_ed_fp16.lmdb').exists():
                    self._ed_path = str(up / 'ukbb_sax_ed_fp16.lmdb')
                    break
        # Target and conditioning image must show the same moment of the
        # cardiac cycle. On LRZ the targets were the cycle-averaged heart (the
        # Fourier DC term) and the images an ED snapshot, silently costing
        # ~10 dB of ceiling. Every store now carries a phase tag; untagged
        # legacy stores are read as what they are. See cardiac/phase.py.
        from . import phase as _ph
        src_meta = self._store_meta(self.lmdb_path)
        self._src_channels = int((src_meta.get('shape') or [0, 84])[-1])
        # On-the-fly phase: targets = the fitted series evaluated at acquisition
        # frame `phase_frame`, straight from the 84-channel store.
        self._phase_t = None
        if phase_frame is not None:
            if self._src_channels != 84:
                raise ValueError(f'phase_frame needs the 84-channel fit store, '
                                 f'{self.lmdb_path} has {self._src_channels}')
            self.target_phase = _ph.instant(int(phase_frame), int(n_frames))
            self._phase_t = self.target_phase['t']
        else:
            self.target_phase = src_meta.get('phase', _ph.CYCLE_MEAN)
        self.image_phase = (self._store_meta(self._ed_path).get('phase', _ph.ED_LV_ARGMAX)
                            if self._ed_path else _ph.ED_LV_ARGMAX)
        self.allow_phase_mismatch = bool(allow_phase_mismatch)
        # Up to this many acquired slices that were NOT drawn as conditioning,
        # returned as 'held_*' (R_Held of the rendering loss). 0 = off.
        self.held_views = int(held_views)
        _ph.check_same_phase(self.target_phase, self.image_phase,
                             allow=self.allow_phase_mismatch)
        # Resolved lazily by `_npz_path`; remembers which layout answered.
        self._npz_base = None
        self._ed_env = None
        self._ed_index = None
        # The (V, 7, H, W) per-pixel geometry is only read by the conditioner
        # when `coord_dim > 0`, and by the photometric renderer. Under
        # `--channels image-only` both are off, and building it costs a Python
        # loop per cache miss plus 4.13 MB/subject of RAM, an interpolate to
        # 224, and ~700 MB/step of host-to-device traffic -- all discarded. The
        # flag lets the caller say it will not be read, in which case a
        # zero-channel placeholder is emitted to keep the batch schema stable.
        self.need_geometry = bool(need_geometry)
        self.image_size = image_size
        self.n_views = n_views
        self.random_views = random_views
        self.min_views = min_views
        self.static_channels = static_channels
        self.length_scale_mm = float(length_scale_mm)
        self.rng = np.random.default_rng(seed)

        # LMDB env is opened lazily per worker (fork-safety); initialised here
        # so `_read_params` -- called from `_compute_stats` below -- can open
        # it before the caller ever asks for a sample.
        self._env = None
        # Bounded LRU: without a cap, each DataLoader worker's cache grows to
        # cover a large fraction of the ~40k subjects, and at ~300 KB per
        # subject that OOM-kills the workers around a few thousand subjects.
        # 256 keeps each worker under ~80 MB.
        self.max_cache_subjects = int(max_cache_subjects)
        self._cache: OrderedDict[str, dict] = OrderedDict()
        self._features_cache: dict[str, torch.Tensor] = {}

        with open(splits_json) as f:
            splits = json.load(f)
        if split not in splits:
            raise KeyError(f'split {split!r} not in {list(splits)}')
        # Keep only ids backed by both an LMDB record and a real
        # `processed_seg_allax.npz` -- ~880 subject directories are empty, and
        # they would otherwise fail deep inside a DataLoader worker.
        #
        # That check used to be one stat() per id. On a compute node a stat()
        # against this filesystem costs ~34 ms, so 41k ids took ~24 min per
        # split and ~71 min across train/val/test -- burned at every job launch
        # and every requeue, before a single training step. The validated list
        # is therefore precomputed once
        # (`lrz_valid_ids.txt`) and read here as a single file.
        want = list(splits[split])
        ids_file = Path(valid_ids_file) if valid_ids_file else \
            Path(splits_json).with_name('lrz_valid_ids.txt')
        if ids_file.exists():
            valid = set(ids_file.read_text().split(','))
            self.ids = [s for s in want if s in valid]
            source = f'{ids_file.name} ({len(valid):,} ids)'
        else:
            # Fall back to probing the filesystem. Correct, but slow enough
            # that it is worth saying so rather than silently stalling.
            print(f'  [{split}] {ids_file} not found; falling back to one '
                  f'stat() per id -- expect this to take many minutes. '
                  f'Precompute the list of validated ids.', flush=True)
            keys_in_lmdb = set(self._lmdb_keys())
            self.ids = [s for s in want
                        if s in keys_in_lmdb
                        and self._npz_path(s, must_exist=False) is not None]
            source = 'filesystem probe'
        dropped = len(want) - len(self.ids)
        if dropped:
            print(f'  [{split}] dropped {dropped} of {len(want)} ids '
                  f'(via {source})', flush=True)

        # Stats: per-channel mean/std over the static-channel slice of the LMDB
        # on the *train* split. Any other split inherits `stats=` so no leakage.
        if stats is not None:
            self.mean, self.std = stats
        else:
            cache = Path(stats_cache) if stats_cache else None
            if cache and cache.exists():
                z = np.load(cache)
                # A stats cache is per phase too: normalising phase-0 targets
                # with cycle-mean statistics is the same mistake one level down.
                from . import phase as _ph
                cache_phase = (json.loads(str(z['phase'])) if 'phase' in z.files
                               else _ph.CYCLE_MEAN)
                _ph.check_same_phase(self.target_phase, cache_phase,
                                     what=f'targets and stats cache {cache.name}',
                                     allow=self.allow_phase_mismatch)
                self.mean = torch.as_tensor(z['mean'], dtype=torch.float32)
                self.std = torch.as_tensor(z['std'], dtype=torch.float32)
                print(f'  stats loaded from {cache}', flush=True)
            else:
                m, s = self._compute_stats(n_subjects=stats_subjects)
                self.mean = torch.as_tensor(m, dtype=torch.float32)
                self.std = torch.as_tensor(s, dtype=torch.float32)
                if cache is not None:
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    np.savez(cache, mean=m, std=s,
                             phase=json.dumps(self.target_phase))
                    print(f'  stats written to {cache}', flush=True)

        if self.n_semantic:
            # Drop ids the semantic store does not cover -- and say how many,
            # loudly: in production it covers every split subject, so a large
            # number here means the extraction failed, not that this is fine.
            have = self._sem_open()[1]
            n0 = len(self.ids)
            self.ids = [x for x in self.ids if x in have]
            if len(self.ids) < n0:
                print(f'  [{split}] semantic store lacks {n0 - len(self.ids)} of {n0} ids '
                      f'-> dropped', flush=True)
            # Inherited stats (val/test) already carry the semantic channels.
            if self.mean.numel() == self.static_channels:
                sm, ss = self._semantic_stats(semantic_stats, semantic_stats_subjects)
                self.mean = torch.cat([self.mean, sm])
                self.std = torch.cat([self.std, ss])


    # --------------------------------------------------------------- LMDB --
    def _open(self):
        return _shared_env(self.lmdb_path)

    def _lmdb_keys(self) -> list[str]:
        with _shared_env(self.lmdb_path).begin() as txn:
            keys = txn.get(b'__keys__').decode().split('\n')
        return keys

    _META_CACHE: dict[str, dict] = {}

    @classmethod
    def _store_meta(cls, path) -> dict:
        """`__meta__` of an LMDB as a dict ({} only if the store has none).

        Read once per path per process and cached: py-lmdb refuses to open an
        environment a second time in one process, and a reader that swallowed
        that error would quietly report "no phase tag" and let the phase check
        compare against a wrong default. So failures raise.
        """
        if not path:
            return {}
        key = str(Path(path).resolve())
        if key not in cls._META_CACHE:
            with _shared_env(path).begin() as txn:
                raw = txn.get(b'__meta__')
            cls._META_CACHE[key] = json.loads(raw) if raw else {}
        return cls._META_CACHE[key]

    def _open_ed(self):
        """Per-worker handle on the packed ED-frame LMDB (fork-safe)."""
        return _shared_env(self._ed_path)

    def _phase_params(self, sid: str) -> np.ndarray:
        """(K, 12): the fit evaluated at `self._phase_t`, in fitted order."""
        from ...gaussian_splatting.model.gaussians_fourier import FourierSpec, evaluate_packed
        if not hasattr(self, '_spec'):
            self._spec = FourierSpec(n_harmonics=3, n_channels=self.static_channels - 11,
                                     varying=('mu', 'log_s', 'quat', 'logit_w', 'feat'))
        with self._open().begin() as txn:
            buf = txn.get(sid.encode())
        if buf is None:
            raise KeyError(f'{sid} not in LMDB {self.lmdb_path}')
        full = (torch.frombuffer(bytearray(buf), dtype=torch.bfloat16)
                .view(-1, 84).to(torch.float32).numpy())
        return evaluate_packed(full, self._spec, self._phase_t).astype(np.float32)

    def _read_params(self, sid: str) -> np.ndarray:
        """(K, static_channels) fp32 array of the static primitive channels, in fitted order."""
        if self._phase_t is not None:
            return self._phase_params(sid)
        with self._open().begin() as txn:
            buf = txn.get(sid.encode())
        if buf is None:
            raise KeyError(f'{sid} not in LMDB {self.lmdb_path}')
        # 84 channels: a packed Fourier fit (first 12 = DC term). 12 channels:
        # a static store at one phase.
        x = torch.frombuffer(bytearray(buf), dtype=torch.bfloat16).view(
            -1, self._src_channels)
        return x[:, :self.static_channels].to(torch.float32).contiguous().numpy()

    def _compute_stats(self, n_subjects: int) -> tuple[np.ndarray, np.ndarray]:
        """Per-channel mean/std from a random sample of subjects.

        512 subjects x 16384 primitives = 8.4M rows, plenty for a stable
        per-channel estimate at the D=12 that this dataset returns.
        """
        n = min(n_subjects, len(self.ids))
        pick = self.rng.choice(len(self.ids), n, replace=False)
        acc = np.concatenate([self._read_params(self.ids[int(i)]) for i in pick],
                             axis=0)
        m = acc.mean(0)
        s = acc.std(0)
        s = np.where(s < 1e-6, 1.0, s)
        print(f'  stats over {n} subjects ({acc.shape[0]:,} rows), '
              f'mean range [{m.min():.3f}, {m.max():.3f}] '
              f'std range [{s.min():.3f}, {s.max():.3f}]', flush=True)
        return m.astype(np.float32), s.astype(np.float32)

    # -------------------------------------------------------- conditioning --
    @staticmethod
    def _pick_ed_frame(seg_sax: np.ndarray) -> int:
        """ED = LV-argmax phase, matching the paper convention."""
        lv_vol = (seg_sax == SEG_LV).sum(axis=(0, 1, 2))
        return int(lv_vol.argmax())

    def _read_sax_ed(self, sid: str) -> tuple[np.ndarray, int] | None:
        """(H, W, S) normalised ED frame from the packed store, or None.

        Reads ~295 KB instead of decoding the 59 MB of cine frames in
        `processed_seg_allax.npz` -- measured at 95% of per-sample cost once
        the geometry work was removed.
        """
        if self._ed_path is None:
            return None
        if self._ed_index is None:
            with self._open_ed().begin() as txn:
                self._ed_index = json.loads(txn.get(b'__index__'))
        meta = self._ed_index.get(sid)
        if meta is None:
            return None
        with self._open_ed().begin() as txn:
            buf = txn.get(sid.encode())
        if buf is None:
            return None
        arr = np.frombuffer(buf, np.float16).reshape(meta['shape'])
        return arr.astype(np.float32), int(meta['ed'])

    def _npz_path(self, sid: str, must_exist: bool = True):
        """Locate a subject's `processed_seg_allax.npz` under either layout.

        On 2026-10-03 the shared dataset moved subjects from
        `cardiac_mri/data/<id>/` to `cardiac_mri/<id>/`, and every queued job
        still passes the old `--mri-root`. Trying both keeps those jobs alive
        without resubmitting them, and is a no-op wherever the old path exists.

        The files were re-saved at the same time -- verified against the packed
        ED store: identical voxels (r = 1.00000 at matching frames), but raw
        float16 intensities instead of [0, 1], and every other cine frame
        (25 instead of 50). Nothing here is affected by the rescale: intensities
        come from the ED store, and the decode fallback normalises per subject
        by the ED-frame max exactly as the store was built. The halving only
        touches the ED *segmentation*, which for some subjects is now the
        neighbouring cardiac phase -- so `psnr_vs_gt_myo` is not strictly
        comparable across that date. `psnr_vs_target` and `psnr_vs_gt` are.
        """
        name = 'processed_seg_allax.npz'
        bases = []
        if self._npz_base is not None:
            bases.append(self._npz_base)
        bases.append(self.mri_root)
        if self.mri_root.name == 'data':
            bases.append(self.mri_root.parent)
        for b in dict.fromkeys(bases):            # ordered de-duplication
            p = b / sid / name
            if p.exists():
                self._npz_base = b
                return p
        if not must_exist:
            return None
        raise FileNotFoundError(
            f'{sid}: {name} not found under ' + ' or '.join(str(b / sid) for b in bases))

    def _load_conditioning(self, sid: str) -> dict:
        if sid in self._cache:
            self._cache.move_to_end(sid)                       # LRU touch
            return self._cache[sid]

        packed = self._read_sax_ed(sid)
        if packed is not None:
            stack, ed = packed                                 # already [0,1]
            seg_sax = None                                     # not needed here
        else:
            # Fall back to the original NPZ. Correct but ~200 ms/sample.
            npz = np.load(self._npz_path(sid))
            seg_sax = npz['seg_sax']                               # (H,W,S,T)
            sax = npz['sax'].astype(np.float32)                    # (H,W,S,T)
            ed = self._pick_ed_frame(seg_sax)
            stack = sax[..., ed]                                   # (H,W,S)
            # Per-subject normalisation to [0, 1], matching the packed store.
            m = stack.max()
            if m > 0:
                stack = stack / m
            stack = np.clip(stack, 0.0, 1.0)

        H, W, S = stack.shape
        # Prefer the per-subject frame the primitives were actually fit in.
        # Format: R identity, origin volume-centre world mm, affine the real
        # (per-acquisition) 4x4 SAX affine. `fit_cardiac_frame` would refit an
        # anatomical basis instead, which is *not* the basis the primitives
        # live in -- rendering under a refit frame silently rotates them.
        aff = None
        R = None
        origin = None
        length_scale_mm = self.length_scale_mm
        if self.frames_root is not None:
            fpath = self.frames_root / f'{sid}.npz'
            if fpath.exists():
                fz = np.load(fpath)
                R = fz['R'].astype(np.float64)
                origin = fz['origin'].astype(np.float64)
                aff = fz['affine'].astype(np.float64)
                length_scale_mm = float(fz['length_scale_mm'])
        if aff is None:                            # segmentation-fit fallback
            aff = _canonical_affine((H, W))
            if seg_sax is None:
                # The packed ED store carries intensities only, so the
                # segmentation has to come from the original NPZ. This path
                # only runs when `frames_root` is unavailable; with frames
                # present (the normal case) no segmentation is read at all.
                seg_sax = np.load(self._npz_path(sid))['seg_sax']
            seg_ed = seg_sax[..., ed]
            try:
                R, origin, _report = fit_cardiac_frame(seg_ed, aff)
            except ValueError:                     # empty LV/MYO
                myo = (seg_ed == SEG_MYO)
                if myo.any():
                    ii, jj, kk = np.where(myo)
                    w = np.stack([ii, jj, kk], axis=1) @ aff[:3, :3].T + aff[:3, 3]
                    origin = w.mean(0)
                else:
                    origin = np.array([H * IN_PLANE_MM * 0.5,
                                       W * IN_PLANE_MM * 0.5,
                                       S * THROUGH_PLANE_MM * 0.5])
                R = np.eye(3, dtype=np.float64)

        if self.need_geometry:
            thickness = float(np.linalg.norm(aff[:3, 2]))
            geom = torch.from_numpy(slice_geometry(
                aff, stack.shape[:2], S, R, origin, length_scale_mm, thickness))
        else:
            # Zero-channel placeholder: keeps the batch schema and every
            # `geometry[sel]` / interpolate / `.to(device)` call downstream
            # valid, at no memory or transfer cost.
            geom = torch.empty((S, 0, H, W), dtype=torch.float32)

        entry = {
            'params': None,                                        # lazy
            'slices': torch.from_numpy(stack.transpose(2, 0, 1)[:, None]),
            'geometry': geom,
            'n_slices': S,
            'features': None,
            # Kept alongside the tensors so `geometry(sid)` -- which
            # `log_render_figures` calls -- does not have to re-run the frame
            # calculation.
            '_frame': {
                'R': R,
                'origin': origin.astype(np.float64),
                'affine': aff,
                'length_scale_mm': length_scale_mm,
                'volume_shape': (H, W, S),
            },
            '_sax_ed': stack,                                      # (H,W,S), float32 in [0,1]
        }
        self._cache[sid] = entry
        # LRU evict once we exceed the cap. Order is insertion order (Python
        # OrderedDict), moved on each hit above.
        while len(self._cache) > self.max_cache_subjects:
            self._cache.popitem(last=False)
        return entry

    # -------------------------------------------------------------- sample --
    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i) -> dict:
        # (index, k) from views.SliceCountBatchSampler: condition on k slices,
        # padded to k (the batch's shared count). A plain index pads to n_views.
        i, k_batch = i if isinstance(i, tuple) else (i, None)
        width = self.n_views if k_batch is None else int(k_batch)
        sid = self.ids[i]
        e = self._load_conditioning(sid)
        V = e['n_slices']

        # Read the primitive target lazily on first access to keep the RAM
        # footprint reasonable across 40k subjects.
        if e['params'] is None:
            e['params'] = torch.from_numpy(self._read_params(sid))

        k = width
        if self.random_views and k_batch is None:
            k = int(self.rng.integers(self.min_views, self.n_views + 1))
        k = min(k, V)

        sel = np.sort(self.rng.choice(V, k, replace=False))
        img = e['slices'][sel]
        geo = e['geometry'][sel]
        feats = None
        if sid in self._features_cache:
            feats = self._features_cache[sid][sel]

        # Compare BOTH spatial dims. Testing only shape[-1] was wrong: every
        # subject is 128 wide, so at --image-size 224 the mismatch always
        # triggered and every sample came out 224x224, while at --image-size
        # 128 the check passed and the 4 subjects of 45,681 whose height is
        # 120 or 114 slipped through at native size. Those poison whichever
        # batch they land in -- `default_collate` cannot stack ragged tensors
        # and dies with "Trying to resize storage that is not resizable",
        # at a random step rather than deterministically.
        if tuple(img.shape[-2:]) != (self.image_size, self.image_size):
            img = torch.nn.functional.interpolate(
                img, size=(self.image_size, self.image_size),
                mode='bilinear', align_corners=False)
            # `interpolate` rejects a zero-channel tensor outright, so the
            # placeholder is reshaped rather than resampled.
            geo = (torch.nn.functional.interpolate(
                       geo, size=(self.image_size, self.image_size),
                       mode='bilinear', align_corners=False)
                   if geo.shape[1] > 0
                   else geo.new_empty((geo.shape[0], 0,
                                       self.image_size, self.image_size)))

        mask = torch.zeros(width, dtype=torch.bool)
        mask[:k] = True
        if k < width:
            pad = width - k
            img = torch.cat([img, img.new_zeros((pad, *img.shape[1:]))], 0)
            geo = torch.cat([geo, geo.new_zeros((pad, *geo.shape[1:]))], 0)
            if feats is not None:
                feats = torch.cat(
                    [feats, feats.new_zeros((pad, *feats.shape[1:]))], 0)

        # Fail here, loudly and with the subject id, rather than inside
        # `default_collate` thousands of steps later. Every ragged-shape bug in
        # this dataset surfaces as an opaque "Trying to resize storage that is
        # not resizable" from a worker process, which names neither the tensor
        # nor the subject; the cost of this check is one tuple compare.
        want = (width, self.image_size, self.image_size)
        got_i = (img.shape[0], img.shape[2], img.shape[3])
        got_g = (geo.shape[0], geo.shape[2], geo.shape[3])
        if got_i != want or got_g != want:
            raise RuntimeError(
                f'{sid}: ragged sample. slices {tuple(img.shape)} geometry '
                f'{tuple(geo.shape)}, expected (V={width}, C, '
                f'{self.image_size}, {self.image_size}). A batch containing '
                f'this would fail in collate at a random step.')

        if self.held_views:
            rest = np.setdiff1d(np.arange(V), sel)
            if len(rest) > self.held_views:
                rest = np.sort(self.rng.choice(rest, self.held_views, replace=False))
            hs, hg = e['slices'][rest], e['geometry'][rest]
            if len(rest) and tuple(hs.shape[-2:]) != (self.image_size, self.image_size):
                hs = torch.nn.functional.interpolate(hs, size=(self.image_size, self.image_size),
                                                     mode='bilinear', align_corners=False)
                hg = torch.nn.functional.interpolate(hg, size=(self.image_size, self.image_size),
                                                     mode='bilinear', align_corners=False)
            n_pad = self.held_views - len(rest)
            if n_pad:
                hs = torch.cat([hs, hs.new_zeros((n_pad, hs.shape[1], self.image_size, self.image_size))], 0)
                hg = torch.cat([hg, hg.new_zeros((n_pad, hg.shape[1], self.image_size, self.image_size))], 0)
            held = {'held_slices': hs, 'held_geometry': hg,
                    'held_mask': torch.arange(self.held_views) < len(rest)}
        params = e['params']
        if self.n_semantic:
            params = torch.cat([params, self._semantic(sid, params, e['_frame'])], dim=1)
        z1 = (params - self.mean) / self.std
        out = {'z1': z1, 'slices': img, 'geometry': geo, 'mask': mask,
               'subject': sid}
        if self.held_views:
            out.update(held)
        if feats is not None:
            out['features'] = feats
        return out

    # ------------------------------------------------------------ caching --
    @torch.no_grad()
    def precompute_features(self, conditioner, device, batch: int = 8):
        """Optional per-subject feature cache.

        The frozen backbone would otherwise re-encode the same ED SAX stack on
        every step. Caching every subject at 46k subjects x 9 slices x 256
        tokens x 384 dim uses tens of GB of RAM, so this is opt-in: callers
        skip it (see `--no-feature-cache` in train_cardiac) when the RAM
        budget is tight or when the dataset is too large.
        """
        for sid in self.ids:
            e = self._load_conditioning(sid)
            img = e['slices']
            if tuple(img.shape[-2:]) != (self.image_size, self.image_size):
                img = torch.nn.functional.interpolate(
                    img, size=(self.image_size, self.image_size),
                    mode='bilinear', align_corners=False)
            f = conditioner.encode_stack(img[None].to(device))[0].cpu()
            self._features_cache[sid] = f
        return self

    # -------------------------------- rendering-side geometry accessors --
    def geometry(self, sid: str) -> dict:
        """Same shape as `rendering.subject_geometry` in the frg_dataset path.

        `figure_reconstruction` and the volume-PSNR probe want a dict of
        `{R, origin, affine, length_scale_mm, volume_shape}`. TUM builds this
        during fitting and writes it to `subjects/{sid}.npz` next to `params`.
        Here we return the *canonical* frame the LMDB dataset already builds
        for the conditioner: identity rotation, myocardial-centroid origin,
        canonical (1.83, 1.83, 10) mm affine, `length_scale_mm=60`. The frame
        is not the one the primitives were fit against at TUM, so plane names
        ("SA z=0mm", "LA y=0mm") are only self-consistent for the target-vs-
        generated comparison, not anatomically labelled short/long axis.
        """
        return dict(self._load_conditioning(sid)['_frame'])

    def sax_ed(self, sid: str) -> np.ndarray:
        """(H, W, S) ED SAX stack normalised to [0, 1] -- for the source panel."""
        return self._load_conditioning(sid)['_sax_ed']

    def subject(self, sid: str):
        """A `gaussian_splatting.data.loading.Subject` built from the sparse SAX.

        On TUM `VolumePSNRProbe` scores primitives against a densified 128^3
        reference volume (`dense_synth_sa_ED_cropped.nii.gz`). Those files are
        not on LRZ, so this returns the raw ED SAX stack (128, 128, 9) as the
        reference instead. Rendering the primitives at these 9 slice locations
        and scoring the result answers "does the model fit the acquired SAX
        data" -- a sparser metric than the paper's densified probe but the
        strongest ground-truth-side one available here.
        """
        from ...gaussian_splatting.data.loading import Subject
        e = self._load_conditioning(sid)
        frame = e['_frame']
        aff = np.asarray(frame['affine'], dtype=np.float64)
        # sax is float32 in [0, 1]; the probe wants [-1, 1] (data_range=2.0).
        intensity = (e['_sax_ed'].astype(np.float32) * 2.0 - 1.0)
        npz_path = self._npz_path(sid, must_exist=False)
        tum_seg = self.mri_root / sid / 'seg_sa_cropped.nii.gz'
        if npz_path is not None:
            # LRZ: the ED segmentation off the processed NPZ.
            seg = np.asarray(np.load(npz_path)['seg_sax'], dtype=np.int64)
            label = np.ascontiguousarray(seg[..., self._pick_ed_frame(seg)])
        elif tum_seg.exists():
            # TUM: the UKBB segmentation of the very file the Gaussians were
            # fitted to (same crop, grid and 50 frames), at the image's frame.
            import nibabel as nib
            seg_frame = int(self.image_phase['frame']) if self.image_phase.get('kind') == 'instant' else 0
            seg = nib.load(str(tum_seg)).dataobj
            label = np.ascontiguousarray(np.asarray(seg[..., seg_frame]), dtype=np.int64)
            if label.shape != intensity.shape:
                raise ValueError(f'{sid}: segmentation {label.shape} vs image {intensity.shape}')
        else:
            raise FileNotFoundError(f'{sid}: no segmentation (neither the LRZ NPZ nor {tum_seg})')
        zooms = np.linalg.norm(aff[:3, :3], axis=0).astype(np.float64)
        return Subject(subject_id=sid,
                       intensity=intensity,
                       label=label,
                       affine=aff,
                       zooms=zooms,
                       R=np.asarray(frame['R'], dtype=np.float64),
                       origin=np.asarray(frame['origin'], dtype=np.float64),
                       report={'note': 'sparse SAX (9 slices) LRZ subject'})

    # ------------------------------------------------------------ semantic --
    def _sem_open(self):
        """Lazy, per-worker LMDB handle and index (fork-safe, like the others)."""
        env = _shared_env(self.semantic_lmdb, max_readers=512)  # per process, never cached
        if self._sem_index is None:
            with env.begin() as t:
                m = json.loads(t.get(b'__index__').decode())
            if self.semantic_dims > m['d']:
                raise ValueError(f'semantic_dims={self.semantic_dims} but the store holds {m["d"]}')
            self._sem_index = m['subjects']
            self._sem_d = int(m['d'])
            # One feature map per slice (a per-frame encoder such as DINOv2);
            # the token grid is 16 x 16 on the 128-px image.
            self._sem_nt = int(m.get('n_phase', 1))
            if self._sem_nt != 1:
                raise ValueError(f'semantic store has {self._sem_nt} temporal patches per slice; '
                                 'only per-frame stores (n_phase = 1) are supported')
            if int(m.get('grid', 16)) != 16:
                raise ValueError(f'semantic store grid {m.get("grid")} != 16')
            # The store declares its phase; it must be the targets' phase like
            # the images.
            if 'phase' in m:
                from . import phase as _ph
                _ph.check_same_phase(self.target_phase, m['phase'],
                                     what='targets and semantic features',
                                     allow=self.allow_phase_mismatch)
        return env, self._sem_index

    def _semantic(self, sid: str, params: torch.Tensor, frame: dict) -> torch.Tensor:
        """(N, n_semantic) label probabilities and encoder features at each Gaussian.

        1. Gaussian centre -> world mm -> SAX voxel (i, j, k): the same frame the
           primitives were fit in, `world = mu * ls @ R + origin`, then the
           inverse SAX affine. k is a continuous slice coordinate.
        2. Trilinear lookup with grid_sample (align_corners=True, so integer
           indices are voxel / token centres): labels in the (S, 128, 128)
           segmentation, features in the (S, 16, 16) token map, whose token
           (a, b) is centred on pixel (8a + 3.5, 8b + 3.5). Anything outside the
           stack or the grid takes the nearest edge value (padding 'border').
        Labels come out as class probabilities, since a Gaussian between two
        slices or at a boundary interpolates between classes.
        """
        env, idx = self._sem_open()
        m = idx[sid]
        S, d, nt = int(m['S']), self._sem_d, self._sem_nt
        with env.begin() as t:
            buf = t.get(sid.encode())
        nf = S * nt * 16 * 16 * d

        mu = params[:, :3].double().numpy()
        R = np.asarray(frame['R'], np.float64); org = np.asarray(frame['origin'], np.float64)
        aff = np.asarray(frame['affine'], np.float64); ls = float(frame['length_scale_mm'])
        world = mu * ls @ R + org
        vox = (np.linalg.inv(aff) @ np.c_[world, np.ones(len(world))].T).T[:, :3]
        i, j, k = (torch.from_numpy(vox[:, c]).float() for c in range(3))
        zc = 2.0 * k / max(S - 1, 1) - 1.0
        out = []
        if self.semantic_labels:
            seg = np.frombuffer(buf, dtype=np.uint8, offset=nf * 2,
                                count=128 * 128 * S).reshape(128, 128, S)
            oh = torch.from_numpy(np.stack([(seg == c) for c in range(N_LABELS)])).float()
            vol = oh.permute(0, 3, 1, 2)[None]                    # (1, 4, S, 128, 128)
            g = torch.stack([2 * j / 127 - 1, 2 * i / 127 - 1, zc], -1).view(1, 1, 1, -1, 3)
            out.append(torch.nn.functional.grid_sample(
                vol, g, mode='bilinear', padding_mode='border', align_corners=True
            ).view(N_LABELS, -1).T)
        if self.semantic_dims:
            feat = np.frombuffer(buf, dtype=np.float16, count=nf).reshape(S, nt, 16, 16, d)
            feat = torch.from_numpy(feat[..., :self.semantic_dims].astype(np.float32))
            fm = feat[:, 0]                                        # (S, 16, 16, dd)
            vol = fm.permute(3, 0, 1, 2)[None]                    # (1, dd, S, 16, 16)
            g = torch.stack([2 * ((j - 3.5) / 8) / 15 - 1, 2 * ((i - 3.5) / 8) / 15 - 1, zc],
                            -1).view(1, 1, 1, -1, 3)
            out.append(torch.nn.functional.grid_sample(
                vol, g, mode='bilinear', padding_mode='border', align_corners=True
            ).view(self.semantic_dims, -1).T)
        return torch.cat(out, 1)

    def _semantic_stats(self, cache, n_subjects: int):
        """Mean/std of the semantic channels, cached like the
        base stats. Computed from the Gaussians themselves, not the token maps:
        the Gaussians do not sample the field of view uniformly."""
        cache = Path(cache) if cache else None
        self._sem_open()
        key = f'{self.semantic_lmdb}|patch=0'
        if cache and cache.exists():
            z = np.load(cache)
            if z['mean'].shape[0] == self.n_semantic and str(z.get('key', '')) == key:
                print(f'  semantic stats loaded from {cache}', flush=True)
                return (torch.as_tensor(z['mean'], dtype=torch.float32),
                        torch.as_tensor(z['std'], dtype=torch.float32))
        s1 = np.zeros(self.n_semantic); s2 = np.zeros(self.n_semantic); n = 0
        for sid in self.ids[:n_subjects]:
            e = self._load_conditioning(sid)
            prm = torch.from_numpy(self._read_params(sid))
            x = self._semantic(sid, prm, e['_frame']).double().numpy()
            s1 += x.sum(0); s2 += (x ** 2).sum(0); n += len(x)
        m = s1 / n
        sdv = np.sqrt(np.maximum(s2 / n - m ** 2, 1e-12))
        # A label channel that is constant over the sample would get std ~0 and
        # explode on standardisation; floor it.
        sdv = np.maximum(sdv, 1e-3)
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, mean=m.astype(np.float32), std=sdv.astype(np.float32), key=key)
            print(f'  semantic stats written to {cache} ({n} Gaussians)', flush=True)
        return torch.as_tensor(m, dtype=torch.float32), torch.as_tensor(sdv, dtype=torch.float32)

    # -------------------------------------------------------------- utils --
    def denormalise(self, z: torch.Tensor) -> torch.Tensor:
        return z * self.std.to(z.device) + self.mean.to(z.device)

    @property
    def n_channels(self) -> int:
        return int(self.mean.numel())
