"""Training pairs from the world-space data: the Cholesky Gaussian fits (scripts/data/build_gaussian_dataset.py) as
targets, the preprocessed SAX stacks they were fit to as conditioning.

  targets       <gauss_root>/<eid>/gaussians.npz (one K per dataset: mean_psf_gaussians_k1024 / 2048 / 4096), the
                fitter's own unconstrained parameters, 10 channels in the 'chol' layout (slice_render.LAYOUT):
                    0:3 mu (world mm / length_scale) | 3:6 L_diag raw | 6:9 L_offdiag raw | 9:10 raw intensity
                + optional DINOv2 semantic channels looked up at each centre (scripts/data/pack_dinov2_semantic.py)
  conditioning  <image_root>/<eid>/SAX.nii.gz at the fitted frame (uint8 / 255), its per-pixel geometry
                (slice_geometry in the world frame: R = I, origin 0, positions / length_scale) and the SAX_region
                mask (the fits only saw those voxels; the photometric terms use it as a weight)

Memory (2026-11-22): a subject is held compactly -- the fitted frame as uint8, the region mask, the affine and the
target parameters (~0.25 MB at 110 x 110 x 9, K 1024); the 7-channel per-pixel geometry is not stored (it was 83 % of a
decoded subject) but computed from the affine for the selected slices at the output size (geometry_at: exactly the
stored geometry bilinearly resized, as before). preload() puts every subject in RAM when the job's memory allows
(else the per-worker LRU of decoded subjects, max_cache_subjects, as before), promote_to_gpu() moves as many as a VRAM
budget allows; samples are then built where their subject lives and returned on out_device. Every file read is
retried (transient errors of the shared filesystem: 2026-11-22, two runs died on an I/O error).
  splits        <image_root>/{train,val,test}_subjects.txt, restricted to subjects with a fit -- or, for evaluation
                splits (require_fits=False, e.g. val / test), every listed subject with a SAX stack: a subject without
                a fit is conditioned on and scored against its images like any other, it only has no target (z1 None).
                fits_root: where the split's <eid>/gaussians.npz live (default gauss_root, whose config.json always
                describes the forward model), e.g. the single-subject val fits of the same recipe

The world frame is already canonical (x LV -> RV, z base -> apex, origin at the septal point), so no per-subject
frame is needed: Gaussian centres and pixel positions share one coordinate system, as RoPE assumes.

A sample is the same dict the other cardiac datasets return (z1, slices, geometry, mask, subject, + held_* with
held_views, + features with a feature cache), plus `region` / `held_region`. Indexing with (i, k) from
views.SliceCountBatchSampler conditions on k slices padded to k; a plain index pads to n_views.
"""

from __future__ import annotations

import contextlib
import json
import os
import threading
import time
import zipfile
import zlib
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

from .data_lmdb import _shared_env    # one handle per process, inherited ones closed after fork

N_CHOL = 10
THICKNESS_MM = 8.0          # UK Biobank SAX slice thickness (10 mm spacing); the fits' PSF uses the same
GRID = 16                   # DINOv2 token grid of the semantic store
READ_ERRORS = (OSError, EOFError, zlib.error, zipfile.BadZipFile, ValueError, nib.filebasedimages.ImageFileError)
READ_DELAYS = (2, 4, 8, 16, 32, 64)        # s between attempts (~2 min in all): the filesystem's blips are short


def with_retries(fn, what: str):
    """fn() with retries on read errors of the shared filesystem (a missing file is not retried)."""
    for attempt, delay in enumerate((*READ_DELAYS, None)):
        try:
            return fn()
        except FileNotFoundError:
            raise
        except READ_ERRORS as e:
            if delay is None:
                raise
            print(f'  read error ({what}, attempt {attempt + 1}): {e}; retrying in {delay} s', flush=True)
            time.sleep(delay)


def geometry_at(affine, idx, shape: tuple[int, int], out_hw: tuple[int, int], length_scale_mm: float,
                thickness_mm: float = THICKNESS_MM, device='cpu') -> torch.Tensor:
    """(len(idx), 7, Ho, Wo) per-pixel geometry (data.slice_geometry with R = I, origin 0) of the slices idx of a stack
    of in-plane shape (H, W) at the output size out_hw, computed from the affine. Equal (to float32 rounding) to
    slice_geometry at (H, W) resized with F.interpolate(bilinear, align_corners=False), which samples the linear
    position field at source index (o + 0.5) * H / Ho - 0.5 clamped to [0, H - 1]."""
    H, W = shape
    Ho, Wo = out_hw
    A = torch.as_tensor(np.asarray(affine, np.float64), device=device)
    i = torch.arange(Ho, dtype=torch.float64, device=device)
    j = torch.arange(Wo, dtype=torch.float64, device=device)
    if (Ho, Wo) != (H, W):
        i = ((i + 0.5) * H / Ho - 0.5).clamp(0, H - 1)
        j = ((j + 0.5) * W / Wo - 0.5).clamp(0, W - 1)
    k = torch.as_tensor(np.asarray(idx), dtype=torch.float64, device=device)
    pos = (A[:3, 0].view(1, 3, 1, 1) * i.view(1, 1, Ho, 1) + A[:3, 1].view(1, 3, 1, 1) * j.view(1, 1, 1, Wo)
           + A[:3, 2].view(1, 3, 1, 1) * k.view(-1, 1, 1, 1) + A[:3, 3].view(1, 3, 1, 1)) / length_scale_mm
    n = A[:3, 2] / A[:3, 2].norm().clamp_min(1e-8)
    out = torch.empty((len(k), 7, Ho, Wo), dtype=torch.float32, device=device)
    out[:, 0:3] = pos.float()
    out[:, 3:6] = n.float().view(1, 3, 1, 1)
    out[:, 6] = thickness_mm / length_scale_mm
    return out


def available_ram_bytes() -> int:
    """What this process may still allocate: the node's MemAvailable, capped by the job's cgroup limit (SLURM --mem)."""
    avail = None
    with contextlib.suppress(OSError, ValueError):
        for line in open('/proc/meminfo'):
            if line.startswith('MemAvailable:'):
                avail = int(line.split()[1]) * 1024
    with contextlib.suppress(OSError, ValueError, IndexError):
        for line in open('/proc/self/cgroup'):
            hid, ctrl, path = line.strip().split(':', 2)
            if hid == '0':                                                   # cgroup v2
                base = Path('/sys/fs/cgroup') / path.lstrip('/')
                lim, use = base / 'memory.max', base / 'memory.current'
            elif 'memory' in ctrl.split(','):                                # cgroup v1
                base = Path('/sys/fs/cgroup/memory') / path.lstrip('/')
                lim, use = base / 'memory.limit_in_bytes', base / 'memory.usage_in_bytes'
            else:
                continue
            if lim.exists() and lim.read_text().strip() not in ('max', ''):
                left = int(lim.read_text()) - int(use.read_text())
                if left < (1 << 60):
                    avail = left if avail is None else min(avail, left)
    mem_mb = os.environ.get('SLURM_MEM_PER_NODE')                # the job's --mem (MB), when the cgroup is not visible
    if mem_mb and mem_mb.isdigit():
        rss = 0
        with contextlib.suppress(OSError, ValueError):
            for line in open('/proc/self/status'):
                if line.startswith('VmRSS:'):
                    rss = int(line.split()[1]) * 1024
        left = int(mem_mb) * 2 ** 20 - rss
        avail = left if avail is None else min(avail, left)
    if avail is None:
        import psutil
        avail = psutil.virtual_memory().available
    return int(avail)


@contextlib.contextmanager
def gpu_busy(device, duty: float = 0.3):
    """Keep the GPU working (a matmul loop at ~duty of the time) during long CPU / filesystem phases such as preload:
    the cluster ends jobs whose GPU idles for 20-40 min. No-op without CUDA."""
    if torch.device(device).type != 'cuda':
        yield
        return
    stop = threading.Event()

    def loop():
        x = torch.randn(2048, 2048, device=device)
        while not stop.is_set():
            t = time.time()
            for _ in range(4):
                x = torch.tanh(x @ x)
            torch.cuda.synchronize(device)
            stop.wait(max((time.time() - t) * (1 - duty) / duty, 0.001))

    th = threading.Thread(target=loop, daemon=True)
    th.start()
    try:
        yield
    finally:
        stop.set()
        th.join(timeout=30)


def split_ids(image_root: Path, gauss_root: Path, split: str, require_fits: bool = True) -> list[str]:
    ids = (image_root / f'{split}_subjects.txt').read_text().split()
    if require_fits:
        return [s for s in ids if (gauss_root / s / 'gaussians.npz').exists()]
    return [s for s in ids if (image_root / s / 'SAX.nii.gz').exists()]


class WorldGaussianDataset(torch.utils.data.Dataset):

    def __init__(self, gauss_root: str | Path, image_root: str | Path, split: str = 'train',
                 n_views: int = 13, image_size: int = 128, seed: int = 0,
                 stats: tuple[torch.Tensor, torch.Tensor] | None = None,
                 stats_cache: str | Path | None = None, stats_subjects: int = 512,
                 random_views: bool = False, min_views: int = 1, held_views: int = 0,
                 semantic_lmdb: str | Path | None = None, semantic_dims: int = 0,
                 length_scale_mm: float = 60.0, limit: int = 0, max_cache_subjects: int = 4096,
                 subset: int = 0, fits_root: str | Path | None = None, require_fits: bool = True):
        self.gauss_root, self.image_root = Path(gauss_root), Path(image_root)
        self.fits_root = Path(fits_root) if fits_root else self.gauss_root
        self.split = split
        cfg = json.loads((self.gauss_root / 'config.json').read_text())
        self.builder = cfg['builder']
        self.frame = int(self.builder.get('frame', 0))
        self.additive = self.builder.get('render', 'mean') == 'additive'     # the fits' render mode
        self.render_method = 'splat' if self.builder.get('trainer') == 'splat' else 'knn'   # their forward model
        tc = cfg.get('train_config', {})
        self.min_scale_mm = float(tc.get('min_spatial_scale', 0.5))
        self.max_scale_mm = float(tc.get('max_spatial_scale', 40.0))
        self.ids = split_ids(self.image_root, self.fits_root, split, require_fits)
        if limit:
            self.ids = self.ids[:limit]
        if subset:
            # Nested subsets for the data-scaling runs: one fixed shuffled order, the first `subset` of it,
            # so a smaller set is always contained in a larger one.
            order = np.random.default_rng(20261109).permutation(len(self.ids))
            self.ids = sorted(self.ids[i] for i in order[:min(subset, len(self.ids))])
        self.n_views, self.image_size = n_views, image_size
        self.random_views, self.min_views, self.held_views = random_views, min_views, held_views
        self.length_scale_mm = float(length_scale_mm)
        self.rng = np.random.default_rng(seed)
        self.semantic_lmdb = str(semantic_lmdb) if semantic_lmdb else None
        self.semantic_dims = int(semantic_dims)
        if self.semantic_dims and not self.semantic_lmdb:
            raise ValueError('semantic_dims > 0 needs semantic_lmdb')
        self.n_semantic = self.semantic_dims
        self._sem = None
        self._cache: OrderedDict[str, dict] = OrderedDict()
        self._max_cache = max_cache_subjects
        self._store: dict[str, dict] | None = None          # preload(): every subject, compact (RAM and / or VRAM)
        self.out_device = torch.device('cpu')                # where samples are returned (cuda once any is on a GPU)
        self._norm_on: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self._features_cache: dict[str, torch.Tensor] = {}
        self.target_phase = self.image_phase = None
        if stats is not None:
            self.mean, self.std = (torch.as_tensor(x, dtype=torch.float32) for x in stats)
        else:
            self.mean, self.std = self._stats(stats_cache, stats_subjects)
        self.n_channels = int(self.mean.numel())

    # ----------------------------------------------------------- targets --
    def has_fit(self, sid: str) -> bool:
        return (self.fits_root / sid / 'gaussians.npz').exists()

    def _read_params(self, sid: str) -> np.ndarray | None:
        """(K, 10 + semantic_dims) physical (denormalised) target channels; None for a subject without a fit."""
        if not self.has_fit(sid):
            return None

        def read():
            with np.load(self.fits_root / sid / 'gaussians.npz') as f:
                return {k: f[k] for k in ('mus', 'L_diag', 'L_offdiag', 'raw_intensities', 'affine')}
        z = with_retries(read, f'{sid}/gaussians.npz')
        p = np.concatenate([z['mus'] / self.length_scale_mm, z['L_diag'], z['L_offdiag'],
                            z['raw_intensities']], 1).astype(np.float32)
        if self.semantic_dims:
            p = np.concatenate([p, self._semantic(sid, z['mus'], z['affine'])], 1)
        return p

    def _sem_open(self):
        import os
        if self._sem is None or self._sem[2] != os.getpid():   # lazily, per worker (fork-safe)
            env = _shared_env(self.semantic_lmdb)
            with env.begin() as t:
                ix = json.loads(t.get(b'__index__'))
            if self.semantic_dims > ix['d']:
                raise ValueError(f"semantic_dims={self.semantic_dims} but the store holds {ix['d']}")
            if int(ix.get('frame', 0)) != self.frame:
                raise ValueError(f"semantic store is frame {ix.get('frame')}, the targets frame {self.frame}")
            self._sem = (env, ix, os.getpid())
        return self._sem[:2]

    def _semantic(self, sid: str, mus_mm: np.ndarray, affine: np.ndarray) -> np.ndarray:
        """DINOv2 features at each Gaussian centre: world -> SAX voxel -> token grid, trilinear (the lookup of
        scripts/data/pack_dinov2_semantic.py), nearest edge value outside the stack."""
        env, ix = self._sem_open()
        m = ix['subjects'][sid]
        S, H, W, d = m['S'], m['H'], m['W'], ix['d']
        with env.begin() as t:
            feat = np.frombuffer(t.get(sid.encode()), np.float16).reshape(S, GRID, GRID, d)
        vox = (np.linalg.inv(affine) @ np.c_[mus_mm, np.ones(len(mus_mm))].T).T[:, :3]
        u = (vox[:, 0] + 0.5) * GRID / H - 0.5
        v = (vox[:, 1] + 0.5) * GRID / W - 0.5
        g = np.stack([2 * v / (GRID - 1) - 1, 2 * u / (GRID - 1) - 1, 2 * vox[:, 2] / max(S - 1, 1) - 1], -1)
        vol = torch.from_numpy(feat[..., :self.semantic_dims].astype(np.float32)).permute(3, 0, 1, 2)[None]
        out = F.grid_sample(vol, torch.from_numpy(g).float().view(1, 1, 1, -1, 3), mode='bilinear',
                            padding_mode='border', align_corners=True)
        return out.view(self.semantic_dims, -1).T.numpy()

    def _stats(self, cache, n_subjects: int):
        key = f'{self.gauss_root}|{self.semantic_lmdb}|{self.semantic_dims}|ls={self.length_scale_mm}'
        if cache and Path(cache).exists():
            z = np.load(cache)
            if str(z.get('key', '')) == key:
                print(f'  stats loaded from {cache}', flush=True)
                return (torch.as_tensor(z['mean'], dtype=torch.float32),
                        torch.as_tensor(z['std'], dtype=torch.float32))
        sids = [self.ids[i] for i in np.random.default_rng(0).choice(
            len(self.ids), min(n_subjects, len(self.ids)), replace=False)]
        x = np.concatenate([self._read_params(s) for s in sids]).astype(np.float64)
        mean, std = x.mean(0), np.maximum(x.std(0), 1e-6)
        if cache:
            Path(cache).parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, mean=mean, std=std, key=key, subjects=np.array(sids))
            print(f'  stats over {len(sids)} {self.split} subjects -> {cache}', flush=True)
        return torch.as_tensor(mean, dtype=torch.float32), torch.as_tensor(std, dtype=torch.float32)

    def centre_soft_box(self, n_subjects: int = 512) -> tuple[list, list]:
        """The soft box of the normalised Gaussian centres, U(-h, h) + N(0, s^2) per axis (cardiac/soft_box.py: one
        (h, s) shared by x and y, one for z), over (up to) n_subjects subjects with a fit (a fixed draw): the
        'statistics' sampler start (flow/matching.py sampler_start). -> (h[3], s[3])"""
        from .soft_box import fit_centres
        ids = [s for s in self.ids if self.has_fit(s)]
        sids = [ids[i] for i in np.random.default_rng(0).choice(len(ids), min(n_subjects, len(ids)), replace=False)]
        mu = np.concatenate([np.load(self.fits_root / s / 'gaussians.npz')['mus'] for s in sids]) / self.length_scale_mm
        return fit_centres((mu - self.mean[:3].numpy()) / self.std[:3].numpy())

    def denormalise(self, z: torch.Tensor) -> torch.Tensor:
        return z * self.std.to(z.device) + self.mean.to(z.device)

    # ------------------------------------------------------ conditioning --
    def _read_entry(self, sid: str) -> dict:
        """One subject, compact: the fitted frame (S,1,H,W) as stored (uint8; float32 / 255 for a scaled file), the
        region (S,1,H,W) bool, the in-plane shape, the affine and the target parameters (K, C) float32 or None."""
        def read():
            im = nib.load(self.image_root / sid / 'SAX.nii.gz')
            raw = np.asarray(im.dataobj[..., self.frame] if im.ndim == 4 else im.dataobj)
            reg = np.asarray(nib.load(self.image_root / sid / 'SAX_region.nii.gz').dataobj)
            return np.asarray(im.affine, np.float64), raw, reg
        affine, raw, reg = with_retries(read, f'{sid}/SAX.nii.gz')
        reg = (reg[..., self.frame] if reg.ndim == 4 else reg) > 0
        img = raw if raw.dtype == np.uint8 else np.asarray(raw, np.float32) / 255.0
        H, W, S = img.shape
        p = self._read_params(sid)
        return {'n_slices': S, 'shape': (H, W), 'affine': affine,
                'slices': torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)[:, None])),   # (S,1,H,W)
                'region': torch.from_numpy(np.ascontiguousarray(reg.transpose(2, 0, 1)[:, None])),
                'params': torch.from_numpy(p) if p is not None else None}

    @staticmethod
    def _entry_bytes(e: dict) -> int:
        return sum(t.numel() * t.element_size() for t in (e['slices'], e['region'], e['params']) if t is not None)

    def _load(self, sid: str) -> dict:
        if self._store is not None and sid in self._store:
            return self._store[sid]
        if sid in self._cache:
            self._cache.move_to_end(sid)
            return self._cache[sid]
        e = self._read_entry(sid)
        self._cache[sid] = e
        if len(self._cache) > self._max_cache:
            self._cache.popitem(last=False)
        return e

    @staticmethod
    def _float_slices(t: torch.Tensor) -> torch.Tensor:
        return t.float() / 255.0 if t.dtype == torch.uint8 else t

    def _norm(self, device) -> tuple[torch.Tensor, torch.Tensor]:
        key = str(device)
        if key not in self._norm_on:
            self._norm_on[key] = (self.mean.to(device), self.std.to(device))
        return self._norm_on[key]

    def _views(self, e: dict, idx) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Slices (bilinear), geometry (from the affine) and region (nearest) of the slices idx of entry e at
        image_size, built where e lives and returned on out_device."""
        idx = np.asarray(idx, dtype=np.int64)
        dev, od, sz = e['slices'].device, self.out_device, (self.image_size, self.image_size)
        if len(idx) == 0:
            return (torch.zeros((0, 1, *sz), device=od), torch.zeros((0, 7, *sz), device=od),
                    torch.zeros((0, 1, *sz), dtype=torch.bool, device=od))
        it = torch.as_tensor(idx, device=dev)
        img = self._float_slices(e['slices'][it])
        reg = e['region'][it]
        if tuple(img.shape[-2:]) != sz:
            img = F.interpolate(img, size=sz, mode='bilinear', align_corners=False)
            reg = F.interpolate(reg.float(), size=sz, mode='nearest') > 0.5
        geo = geometry_at(e['affine'], idx, e['shape'], sz, self.length_scale_mm, device=dev)
        return img.to(od, non_blocking=True), geo.to(od, non_blocking=True), reg.to(od, non_blocking=True)

    def _expand(self, e: dict) -> dict:
        """An entry with float slices and the full native-size geometry, on the CPU (evaluation, feature caching): the
        dict the evaluation code reads (n_slices, affine, slices, geometry, region, params)."""
        S = e['n_slices']
        return {'n_slices': S, 'affine': e['affine'], 'shape': e['shape'],
                'slices': self._float_slices(e['slices'].cpu()),
                'region': e['region'].cpu(),
                'geometry': geometry_at(e['affine'], np.arange(S), e['shape'], e['shape'], self.length_scale_mm),
                'params': e['params'].cpu() if e['params'] is not None else None}

    def _resize(self, img, geo, reg):
        """Resize full float slices / geometry / region to image_size (for the expanded entries of conditioning())."""
        sz = (self.image_size, self.image_size)
        if tuple(img.shape[-2:]) == sz:
            return img, geo, reg
        img = F.interpolate(img, size=sz, mode='bilinear', align_corners=False)
        geo = F.interpolate(geo, size=sz, mode='bilinear', align_corners=False)
        reg = F.interpolate(reg.float(), size=sz, mode='nearest') > 0.5
        return img, geo, reg

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i) -> dict:
        i, k_batch = i if isinstance(i, tuple) else (i, None)
        width = self.n_views if k_batch is None else int(k_batch)
        sid = self.ids[i]
        e = self._load(sid)
        V = e['n_slices']
        k = width
        if self.random_views and k_batch is None:
            k = int(self.rng.integers(self.min_views, self.n_views + 1))
        k = min(k, V)
        sel = np.sort(self.rng.choice(V, k, replace=False))
        od = self.out_device
        img, geo, reg = self._views(e, sel)
        feats = self._features_cache[sid][sel].to(od) if sid in self._features_cache else None

        mask = torch.zeros(width, dtype=torch.bool, device=od)
        mask[:k] = True
        if k < width:                                  # zeros, hidden from attention by the mask
            pad = width - k
            img = torch.cat([img, img.new_zeros((pad, *img.shape[1:]))], 0)
            geo = torch.cat([geo, geo.new_zeros((pad, *geo.shape[1:]))], 0)
            reg = torch.cat([reg, reg.new_zeros((pad, *reg.shape[1:]))], 0)
            if feats is not None:
                feats = torch.cat([feats, feats.new_zeros((pad, *feats.shape[1:]))], 0)

        z1 = None
        if e['params'] is not None:
            m, s = self._norm(e['params'].device)
            z1 = ((e['params'] - m) / s).to(od, non_blocking=True)
        out = {'z1': z1, 'slices': img, 'geometry': geo, 'region': reg, 'mask': mask, 'subject': sid}
        if feats is not None:
            out['features'] = feats
        if self.held_views:
            rest = np.setdiff1d(np.arange(V), sel)
            if len(rest) > self.held_views:
                rest = np.sort(self.rng.choice(rest, self.held_views, replace=False))
            hs, hg, hr = self._views(e, rest)
            n_pad = self.held_views - len(rest)
            if n_pad:
                hs = torch.cat([hs, hs.new_zeros((n_pad, *hs.shape[1:]))], 0)
                hg = torch.cat([hg, hg.new_zeros((n_pad, *hg.shape[1:]))], 0)
                hr = torch.cat([hr, hr.new_zeros((n_pad, *hr.shape[1:]))], 0)
            out.update(held_slices=hs, held_geometry=hg, held_region=hr,
                       held_mask=torch.arange(self.held_views, device=od) < len(rest))
        return out

    # ------------------------------------------------------ data caching --
    def preload(self, ram_margin_gb: float = 8.0, workers: int = 16, log=print) -> dict:
        """Every subject into RAM (compact) when it fits: the size estimated from up to 32 subjects' headers and one
        target, against available_ram_bytes() minus ram_margin_gb; read in `workers` threads, with retries. Run it
        inside gpu_busy() on a GPU job. Returns {'mode': 'ram' | 'lazy', 'bytes', 'available', 'n', 'seconds'}."""
        t0, n = time.time(), len(self.ids)
        if not n:
            return {'mode': 'lazy', 'bytes': 0, 'available': 0, 'n': 0, 'seconds': 0.0}
        sample = [self.ids[j] for j in np.random.default_rng(0).choice(n, min(32, n), replace=False)]
        px = []
        for sid in sample:
            shape = with_retries(lambda: nib.load(self.image_root / sid / 'SAX.nii.gz').shape, f'{sid} header')
            px.append(int(np.prod(shape[:3])))
        with_fit = next((s for s in sample if self.has_fit(s)), None)
        p = self._read_params(with_fit) if with_fit else None
        est = int(n * (2 * float(np.mean(px)) * 1.1 + (p.nbytes if p is not None else 0)))
        avail = available_ram_bytes()
        budget = avail - int(ram_margin_gb * 2 ** 30)
        info = {'bytes': est, 'available': avail, 'n': n}
        if est > budget:
            log(f'  data cache: ~{est / 2**30:.2f} GB for {n} subjects > {budget / 2**30:.1f} GB of free RAM '
                f'({avail / 2**30:.1f} GB available - {ram_margin_gb:g} GB margin): per-worker lazy loading', flush=True)
            return {**info, 'mode': 'lazy', 'seconds': round(time.time() - t0, 1)}
        log(f'  data cache: loading {n} subjects (~{est / 2**30:.2f} GB) into RAM ({avail / 2**30:.1f} GB '
            f'available) ...', flush=True)
        store = {}
        with ThreadPoolExecutor(workers) as ex:
            for j, (sid, e) in enumerate(zip(self.ids, ex.map(self._read_entry, self.ids))):
                store[sid] = e
                if (j + 1) % max(1, n // 10) == 0:
                    log(f'    {j + 1} / {n} subjects ({time.time() - t0:.0f} s)', flush=True)
        self._store = store
        self._cache.clear()
        real = sum(self._entry_bytes(e) for e in store.values())
        log(f'  data cache: {n} subjects in RAM, {real / 2**30:.2f} GB, {time.time() - t0:.0f} s', flush=True)
        return {**info, 'mode': 'ram', 'bytes': real, 'seconds': round(time.time() - t0, 1)}

    def promote_to_gpu(self, device, budget_bytes: int) -> tuple[int, int]:
        """Move preloaded subjects (in order) to `device` while their bytes fit budget_bytes; samples are then built
        there (or moved there) and returned on `device`. Returns (subjects moved, bytes moved)."""
        if self._store is None or budget_bytes <= 0:
            return 0, 0
        moved = used = 0
        for sid in self.ids:
            e = self._store[sid]
            if e['slices'].device.type == 'cuda':
                continue
            b = self._entry_bytes(e)
            if used + b > budget_bytes:
                break
            e.update(slices=e['slices'].to(device), region=e['region'].to(device),
                     params=e['params'].to(device) if e['params'] is not None else None)
            moved, used = moved + 1, used + b
        if moved:
            self.out_device = torch.device(device)
        return moved, used

    # ---------------------------------------------------------- helpers --
    def conditioning(self, sid: str) -> dict:
        """The subject's full stack (native size) for evaluation: slices, geometry, region, affine (on the CPU)."""
        return self._expand(self._load(sid))

    @torch.no_grad()
    def precompute_features(self, conditioner, device):
        """Cache the frozen backbone's per-slice features (DINOv2 runs)."""
        for sid in self.ids:
            e = self._expand(self._load(sid))
            img, _, _ = self._resize(e['slices'], e['geometry'], e['region'])
            self._features_cache[sid] = conditioner.encode_stack(img[None].to(device))[0].cpu()
        return self
