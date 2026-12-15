"""Fit a Gaussian representation to every subject's SAX stack: the dataset the generative prior trains on.

Fitter: gaussgen/gaussian_splatting_chol/implemented, its TrainConfig defaults (the sweep winner, "sweep D"),
--render mean / additive, slice PSF on unless --no-psf, --steps optimisation steps. One SAX frame per subject
(--frame, 0 = ED), intensities as stored by the preprocessing (uint8 = round(255 * min(raw / p99.5, 1))) / 255, world
coordinates through each file's affine. With the region (default; --no-region fits the whole stack) only the voxels
inside SAX_region.nii.gz are used: seeds, loss samples, neighbour cache.

The source data (--root) is only read. Layout of --out:
    config.json               the dataset's settings (TrainConfig after resolution, the builder's, the source); every
                              worker checks it, so one dataset never mixes settings
    <eid>/gaussians.npz       mus (N, 3) world mm, L (N, 3, 3) lower Cholesky factor of the precision (P = L L^T),
                              cov (N, 3, 3) = P^-1, intensities (N, C) -- as fitted, PSF excluded --, the raw
                              parameters (L_diag, L_offdiag, raw_intensities: reload exactly), psf_cov (3, 3) of the
                              forward model, affine (4, 4) of the source stack
    <eid>/meta.json           everything about the fit: source files and geometry, settings, metrics (`region`:
                              the fitted voxels, the ones that count; `stack`: every voxel, for reference only),
                              the loss curve, timing, GPU / host / Slurm job, software versions
    index.csv                 one row per subject (`summarize`)
    _control/queue/<eid>/     claims (mkdir: atomic on NFS) with a heartbeat; stale ones are reclaimed
    _control/failed/<eid>.txt the traceback of a failed fit (not retried; delete to retry)
    _control/done.jsonl       one line per finished fit (progress)
    _control/logs/            one log per worker
    _control/DRAIN            touch: every worker stops after its current subject

Workers share the queue: any number, on any machines that see --out, each claiming the next free subject.

    python scripts/data/build_gaussian_dataset.py run --out data/worldspace_preprocess/mean_psf_gaussians_k1024 \
        --K 1024 --steps 10000 --worker-id local-gpu0-a
    python scripts/data/build_gaussian_dataset.py summarize --out data/worldspace_preprocess/mean_psf_gaussians_k1024
    python scripts/data/build_gaussian_dataset.py run --out ... --overwrite     # delete the dataset in --out first
    slurm/build_gaussian_dataset.sbatch                                         # the same workers on Slurm
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
import json
import math
import os
import random
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import asdict
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from render_gaussian_dataset import render_stack  # noqa: E402

_STOP = False


def _on_signal(signum, frame):
    global _STOP
    _STOP = True
    print(f'signal {signum}: finishing the current subject, then exiting', flush=True)


# ------------------------------------------------------------------------------------------------------- config --
def train_config(a):
    from dataclasses import replace
    from gaussgen.gaussian_splatting_chol.implemented import TrainConfig
    from gaussgen.gaussian_splatting_chol.implemented.fit import parse_sets
    from gaussgen.gaussian_splatting_chol.implemented.train_splat import SplatConfig
    Cfg = SplatConfig if getattr(a, 'trainer', 'voxel') == 'splat' else TrainConfig
    kw = {'max_epochs': a.steps} if a.steps else {}
    cfg = Cfg(num_gaussians=a.K, use_psf=a.psf, additive=(a.render == 'additive'), save_checkpoints=False,
              track_every=0, print_every=0, **kw)
    return replace(cfg, **parse_sets(getattr(a, 'set', None) or [], Cfg))


def settings(a) -> dict:
    from gaussgen.gaussian_splatting_chol.implemented.train import _resolve
    tc = {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(_resolve(train_config(a))).items()}
    return {'fitter': 'gaussian_splatting_chol/implemented (TrainConfig defaults)', 'train_config': tc,
            'builder': {'K': a.K, 'render': a.render, 'psf': a.psf, 'use_region': a.region, 'frame': a.frame,
                        'trainer': getattr(a, 'trainer', 'voxel'), 'split': getattr(a, 'split', None),
                        'set': list(getattr(a, 'set', None) or []),
                        'steps': tc['max_epochs'], 'seed': a.seed, 'image': 'SAX.nii.gz',
                        'region': 'SAX_region.nii.gz', 'intensity': 'uint8 / 255'},
            'source': str(Path(a.root).resolve())}


def check_config(out: Path, s: dict):
    f = out / 'config.json'
    if f.exists():
        old = json.loads(f.read_text())
        # TrainConfig fields added after a dataset was started (the PSF widths, compile) are not in its config.json:
        # a field the old config lacks is the same setting when it is still at its default.
        from gaussgen.gaussian_splatting_chol.implemented import TrainConfig
        dflt, otc = asdict(TrainConfig()), dict(old.get('train_config') or {})
        for k, v in s['train_config'].items():
            if k not in otc and (list(dflt[k]) if isinstance(dflt.get(k), tuple) else dflt.get(k)) == v:
                otc[k] = v
        old = {**old, 'train_config': otc}
        if {k: old.get(k) for k in s} != s:
            raise SystemExit(f'{f} exists with different settings; use another --out or --overwrite')
    else:
        tmp = out / f'.config.{os.getpid()}.json'
        tmp.write_text(json.dumps({**s, 'created': now()}, indent=1))
        os.replace(tmp, f)


def clear(out: Path):
    """--overwrite: remove what this script writes into --out (nothing else)."""
    for f in [out / 'config.json', out / 'index.csv', *out.glob('index_w*.jsonl'), *out.glob('*.npz'),
              *out.glob('.*.tmp.npz')]:
        f.unlink(missing_ok=True)
    for d in [out / 'logs', out / 'work', out / '_control',
              *(p for p in out.iterdir() if p.is_dir() and p.name.isdigit())]:
        shutil.rmtree(d, ignore_errors=True)


def now() -> str:
    return datetime.datetime.now().isoformat(timespec='seconds')


def versions() -> dict:
    import faiss
    try:
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True,
                                cwd=Path(__file__).parent, timeout=10).stdout.strip()
        dirty = bool(subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'], capture_output=True,
                                    text=True, cwd=Path(__file__).parent, timeout=10).stdout.strip())
    except (OSError, subprocess.SubprocessError):
        commit, dirty = '', None
    return {'python': sys.version.split()[0], 'torch': torch.__version__, 'cuda': torch.version.cuda,
            'faiss': getattr(faiss, '__version__', ''), 'numpy': np.__version__, 'commit': commit,
            'uncommitted_changes': dirty}


# ------------------------------------------------------------------------------------------------------ metrics --
def ssim_map(a: np.ndarray, b: np.ndarray, window: int = 7) -> np.ndarray:
    """2D SSIM per slice of (X, Y, S) volumes on [0, 1], box window; the map, (X, Y, S)."""
    x = torch.as_tensor(a, dtype=torch.float64).permute(2, 0, 1)[:, None]
    y = torch.as_tensor(b, dtype=torch.float64).permute(2, 0, 1)[:, None]
    pool = lambda v: F.avg_pool2d(v, window, 1, window // 2, count_include_pad=False)   # noqa: E731
    mx, my = pool(x), pool(y)
    vx, vy, cxy = pool(x * x) - mx ** 2, pool(y * y) - my ** 2, pool(x * y) - mx * my
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (vx + vy + c2))
    return s[:, 0].permute(1, 2, 0).numpy()


def psnr(mse: float) -> float:
    return 10 * math.log10(1.0 / max(mse, 1e-12))


def metrics(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> dict:
    """On [0, 1] (data range 1). mask: the fitted voxels."""
    err = pred - gt
    sm = ssim_map(pred, gt)
    out = {}
    for name, m in (('region', mask), ('stack', np.ones_like(mask))):
        e = err[m]
        out[name] = {'psnr': round(psnr(float(np.mean(e ** 2))), 4), 'mse': float(np.mean(e ** 2)),
                     'mae': float(np.mean(np.abs(e))), 'max_abs_error': float(np.max(np.abs(e))),
                     'ssim': round(float(sm[m].mean()), 5), 'n_voxels': int(m.sum()),
                     'psnr_per_slice': [round(psnr(float(np.mean(err[..., k][m[..., k]] ** 2))), 3)
                                        if m[..., k].any() else None for k in range(gt.shape[2])]}
    return out


# ---------------------------------------------------------------------------------------------------------- fit --
def load_stack(d: Path, frame: int, use_region: bool):
    """(SAX.nii.gz image, its frame `frame` (X, Y, S) float32 in [0, 1], the fitted voxels (X, Y, S) bool: the
    SAX_region with use_region, else every voxel) of the subject folder d."""
    im = nib.load(d / 'SAX.nii.gz')
    vol = np.asarray(im.dataobj[..., frame] if im.ndim == 4 else im.dataobj, dtype=np.float32) / 255.0
    region = np.ones(vol.shape, bool)
    if use_region:
        r = nib.load(d / 'SAX_region.nii.gz')
        if not np.allclose(r.affine, im.affine, atol=1e-4):
            raise ValueError('SAX_region affine differs from SAX')
        rv = np.asarray(r.dataobj)
        region = (rv[..., frame] if rv.ndim == 4 else rv) > 0
    return im, vol, region


def fit_one(sid: str, a, out: Path, device: torch.device) -> dict:
    from gaussgen.gaussian_splatting_chol.implemented import fit_stack as voxel_fit_stack
    from gaussgen.gaussian_splatting_chol.implemented.train_splat import fit_stack as splat_fit_stack
    fit_stack = splat_fit_stack if a.trainer == 'splat' else voxel_fit_stack
    t_all = time.time()
    started = now()
    d = Path(a.root) / sid
    im, vol, region = load_stack(d, a.frame, a.region)
    img = torch.as_tensor(vol, device=device)[None]                                    # (1, X, Y, S)
    cfg = train_config(a)
    torch.manual_seed(a.seed)
    torch._dynamo.reset()                              # a fresh compile per subject: no growing cache over thousands
    with open(os.devnull, 'w') as null, contextlib.redirect_stdout(null):   # the fitter prints every 10 steps
        r = fit_stack(out / '_control' / 'work' / sid, img, im.affine, cfg, device,
                      region=torch.as_tensor(region, device=device) if a.region else None)
    g = r['gs_raw']
    with torch.no_grad():
        L = g.get_L_matrix().float()
        P = L @ L.transpose(-1, -2)
        rec = dict(mus=g.mus.float(), L=L, cov=torch.linalg.inv(P), intensities=g.intensities.float(),
                   L_diag=g.L_diag.float(), L_offdiag=g.L_offdiag.float(), raw_intensities=g.raw_intensities.float(),
                   psf_cov=g.psf_cov.float())
    rec = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in rec.items()}
    rcfg = r['cfg']

    # Metrics: the forward model at every voxel of the stack, every Gaussian splatted onto each slice (the
    # slice-splatting trainer's; formerly the K nearest per voxel, which under-reported dense additive fits).
    X, Y, S = vol.shape
    ijk = np.stack(np.meshgrid(np.arange(X), np.arange(Y), np.arange(S), indexing='ij'), -1).reshape(-1, 3)
    pred = render_stack(rec, im.affine, vol.shape, a.psf, a.render == 'additive', dev=str(device))
    m = metrics(pred, vol, region)
    w, _ = np.linalg.eigh(rec['cov'].astype(np.float64))
    sd = np.sqrt(np.clip(w, 0, None))                                                   # (N, 3) std devs in mm
    reg_world = ijk[region.reshape(-1)] @ im.affine[:3, :3].T + im.affine[:3, 3]
    lo, hi = reg_world.min(0), reg_world.max(0)
    inside = np.all((rec['mus'] >= lo) & (rec['mus'] <= hi), 1)
    h = r['history']
    every = max(1, len(h['loss']) // 200)
    hdr = im.header
    j = json.loads((d / 'SAX_centre.json').read_text()) if (d / 'SAX_centre.json').exists() else {}
    meta = {
        'subject': sid, 'status': 'done', 'started': started, 'finished': now(),
        'source': {'dir': str(d.resolve()), 'image': 'SAX.nii.gz', 'region': 'SAX_region.nii.gz' if a.region else None,
                   'shape': [int(s) for s in im.shape], 'zooms': [round(float(z), 5) for z in hdr.get_zooms()],
                   'frame': a.frame, 'n_slices': int(S), 'affine': im.affine.tolist(),
                   'preprocessing_version': j.get('version'), 'centre_method': j.get('centre', {}).get('method')},
        'settings': {'builder': settings(a)['builder'],
                     'train_config': {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(rcfg).items()}},
        'gaussians': {'n': int(rec['mus'].shape[0]), 'channels': int(rec['intensities'].shape[1]),
                      'file': 'gaussians.npz', 'mus_min': rec['mus'].min(0).round(3).tolist(),
                      'mus_max': rec['mus'].max(0).round(3).tolist(),
                      'frac_mus_in_region_bbox': round(float(inside.mean()), 4),
                      'std_mm': {'min': round(float(sd.min()), 4), 'median': round(float(np.median(sd)), 4),
                                 'max': round(float(sd.max()), 4)},
                      'intensity': {'min': round(float(rec['intensities'].min()), 5),
                                    'median': round(float(np.median(rec['intensities'])), 5),
                                    'max': round(float(rec['intensities'].max()), 5)},
                      'psf_cov': rec['psf_cov'].tolist()},
        'metrics': {**m, 'renderer': 'splat',            # all Gaussians (absent: the former K-nearest renderer)
                    'fitter_final_psnr': round(float(r['final_psnr']), 4),
                    'final_loss': float(np.mean(h['loss'][-50:])) if h['loss'] else None},
        'loss_curve': {'step': h['epoch'][::every], 'loss': [round(v, 7) for v in h['loss'][::every]]},
        'timing': {'fit_seconds': round(r['fit_seconds'], 2), 'total_seconds': round(time.time() - t_all, 2)},
        'compute': {'host': socket.gethostname(), 'gpu': torch.cuda.get_device_name(device),
                    'peak_gpu_mem_gb': round(torch.cuda.max_memory_allocated(device) / 2 ** 30, 3),
                    'worker': a.worker_id, 'slurm_job': os.environ.get('SLURM_JOB_ID'),
                    'slurm_array': (f"{os.environ['SLURM_ARRAY_JOB_ID']}_{os.environ.get('SLURM_ARRAY_TASK_ID')}"
                                    if 'SLURM_ARRAY_JOB_ID' in os.environ else None)},
        'software': VERSIONS,
    }
    # The subject's folder appears in one rename, complete.
    tmp = out / '_control' / 'tmp' / f'{sid}.{socket.gethostname()}.{os.getpid()}'
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    np.savez(tmp / 'gaussians.npz', affine=im.affine.astype(np.float64), **rec)
    (tmp / 'meta.json').write_text(json.dumps(meta, indent=1))
    dst = out / sid
    if dst.exists():                                                  # a reclaimed subject finished twice
        shutil.rmtree(dst)
    os.rename(tmp, dst)
    shutil.rmtree(out / '_control' / 'work' / sid, ignore_errors=True)
    return meta


# ------------------------------------------------------------------------------------------------------- worker --
def claim(queue: Path, sid: str, stale_min: float) -> Path | None:
    """Take `sid` (mkdir is atomic, also on NFS); a claim whose heartbeat is older than stale_min is taken over."""
    d = queue / sid
    try:
        d.mkdir(parents=True)
    except FileExistsError:
        hb = d / 'heartbeat'
        try:
            age = (time.time() - hb.stat().st_mtime) / 60.0
        except FileNotFoundError:
            age = (time.time() - d.stat().st_mtime) / 60.0
        if age < stale_min:
            return None
        print(f'reclaiming {sid}, heartbeat {age:.0f} min old', flush=True)
    hb = d / 'heartbeat'
    hb.write_text(f'{socket.gethostname()} {os.getpid()} {a_worker}\n')
    return hb


def append_line(path: Path, line: str, wait: float = 30.0, stale: float = 120.0) -> None:
    """Append one line to a file shared by workers on several machines: appends over NFS are not atomic across
    clients (two workers finishing at once garbled a done.jsonl line, 2026-11-18), so the append is serialised with
    a lock directory (mkdir: atomic on NFS; one older than `stale` seconds is taken over; after `wait` seconds the
    line is appended anyway -- the file is a progress log only) and written with a single write call."""
    lock = path.with_name(path.name + '.lock')
    t0, held = time.time(), False
    while time.time() - t0 < wait:
        try:
            lock.mkdir()
            held = True
            break
        except OSError:                                   # held (FileExistsError; Windows: also PermissionError)
            try:
                if time.time() - lock.stat().st_mtime > stale:
                    lock.rmdir()
                    continue
            except OSError:
                pass
            time.sleep(0.05 + 0.1 * random.random())
    try:
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o660)
        try:
            os.write(fd, (line + '\n').encode())
        finally:
            os.close(fd)
    finally:
        if held:
            with contextlib.suppress(OSError):
                lock.rmdir()


def done_set(ctrl: Path) -> set:
    f = ctrl / 'done.jsonl'
    out = set()
    if f.exists():
        for line in f.read_text().splitlines():
            with contextlib.suppress(json.JSONDecodeError, KeyError):
                out.add(json.loads(line)['subject'])
    return out


def candidates(a) -> list[str]:
    root = Path(a.root)
    if a.subjects:
        return a.subjects
    if getattr(a, 'split', None):                                     # <root>/<split>_subjects.txt, one ID per line
        ids = sorted(ln.strip() for ln in (root / f'{a.split}_subjects.txt').read_text().splitlines() if ln.strip())
        return ids[:a.n] if a.n else ids
    ids = sorted(d.name for d in root.iterdir() if d.is_dir() and (d / 'SAX.nii.gz').exists())
    return ids[:a.n] if a.n else ids


def run(a, fit=None, settings_of=None):
    """The worker loop: claim, fit (fit_one; fit: another fitter with its signature and meta.json layout, e.g.
    build_siren_dataset.py), record. settings_of: the dataset's settings for config.json (default: settings)."""
    global VERSIONS, a_worker
    fit = fit or fit_one
    out = Path(a.out); ctrl = out / '_control'
    for p in ('queue', 'failed', 'logs', 'tmp'):
        (ctrl / p).mkdir(parents=True, exist_ok=True)
    check_config(out, (settings_of or settings)(a))
    VERSIONS = versions()
    a_worker = a.worker_id
    signal.signal(signal.SIGTERM, _on_signal)
    if hasattr(signal, "SIGUSR1"):                                    # not on Windows
        signal.signal(signal.SIGUSR1, _on_signal)
    device = torch.device(a.device)
    subs = candidates(a)
    done = done_set(ctrl)
    todo = [s for s in subs if s not in done]
    random.Random(a.worker_id).shuffle(todo)                  # workers start at different places in the list
    print(f'[{a.worker_id}] {socket.gethostname()} {torch.cuda.get_device_name(device)}: {len(todo):,} to do of '
          f'{len(subs):,} ({len(subs) - len(todo):,} done), budget {a.time_budget / 3600:.1f} h', flush=True)
    t_start, n_ok, n_fail = time.time(), 0, 0
    restart = False
    for sid in todo:
        if _STOP or (ctrl / 'DRAIN').exists():
            print(f'[{a.worker_id}] {"signal" if _STOP else "DRAIN"}: stopping', flush=True)
            break
        if a.time_budget and time.time() - t_start > a.time_budget:
            print(f'[{a.worker_id}] time budget reached, stopping', flush=True)
            break
        if a.max_fits and n_ok + n_fail >= a.max_fits:          # host memory grows per fit: restart the process
            print(f'[{a.worker_id}] {n_ok + n_fail} subjects in this process (--max-fits): exiting to be restarted',
                  flush=True)
            restart = True
            break
        if (out / sid / 'meta.json').exists() or (ctrl / 'failed' / f'{sid}.txt').exists():
            continue
        hb = claim(ctrl / 'queue', sid, a.stale_min)
        if hb is None:
            continue
        beat = threading.Event()

        def heartbeat():
            while not beat.wait(60):
                with contextlib.suppress(OSError):
                    hb.touch()
        threading.Thread(target=heartbeat, daemon=True).start()
        t0 = time.time()
        try:
            meta = fit(sid, a, out, device)
            append_line(ctrl / 'done.jsonl', json.dumps(
                {'subject': sid, 'psnr_region': meta['metrics']['region']['psnr'],
                 'fit_seconds': meta['timing']['fit_seconds'], 'host': meta['compute']['host'],
                 'gpu': meta['compute']['gpu'], 'worker': a.worker_id, 'finished': now()}))
            n_ok += 1
            print(f"[{a.worker_id}] {sid}: PSNR {meta['metrics']['region']['psnr']:.2f} dB, "
                  f"SSIM {meta['metrics']['region']['ssim']:.4f}, fit {meta['timing']['fit_seconds']:.0f} s "
                  f"({n_ok} done here)", flush=True)
        except Exception:                                                              # record, never retry blindly
            n_fail += 1
            (ctrl / 'failed' / f'{sid}.txt').write_text(
                f'{now()} {socket.gethostname()} {a.worker_id}\n{traceback.format_exc()}')
            print(f'[{a.worker_id}] {sid}: FAILED ({traceback.format_exc().splitlines()[-1]})', flush=True)
        finally:
            beat.set()
            shutil.rmtree(ctrl / 'queue' / sid, ignore_errors=True)
            torch.cuda.empty_cache()
    print(f'[{a.worker_id}] exiting: {n_ok} fitted, {n_fail} failed in {(time.time() - t_start) / 3600:.2f} h',
          flush=True)
    return EXIT_RESTART if restart else 0


def reeval(a):
    """Recompute the metrics of the fitted subjects whose meta.json still has the former K-nearest ones (no
    metrics.renderer): the fit's gaussians.npz at every voxel of its stack, every Gaussian splatted onto each slice
    (render_stack, as fit_one now does); the former region / stack metrics are kept under meta['metrics_knn'].
    --shard i/n: every n-th subject from the i-th (parallel tasks). Only meta.json is rewritten (atomically)."""
    out = Path(a.out)
    cfg = json.loads((out / 'config.json').read_text())
    b = cfg['builder']
    root = Path(a.root or cfg['source'])
    i, n = (int(x) for x in a.shard.split('/'))
    dirs = sorted(d for d in out.iterdir() if d.is_dir() and d.name.isdigit())[i::n]
    device = torch.device(a.device)
    t0, n_done, n_skip, n_fail = time.time(), 0, 0, 0
    print(f'{out}: {len(dirs):,} subject folders in shard {a.shard}', flush=True)
    for d in dirs:
        f = d / 'meta.json'
        try:
            meta = json.loads(f.read_text())
        except (OSError, json.JSONDecodeError):
            n_skip += 1                                                   # not finished (or being replaced)
            continue
        if meta['metrics'].get('renderer') == 'splat' and not a.force:
            n_skip += 1
            continue
        try:
            _, vol, region = load_stack(root / d.name, b['frame'], b['use_region'])
            pred = render_stack(np.load(d / 'gaussians.npz'), meta['source']['affine'], vol.shape, b['psf'],
                                b['render'] == 'additive', dev=str(device))
            m = metrics(pred, vol, region)
        except Exception:                                                 # noqa: BLE001 (e.g. NFS errors)
            n_fail += 1
            print(f'{d.name}: FAILED ({traceback.format_exc().splitlines()[-1]})', flush=True)
            continue
        old = meta['metrics']
        if 'renderer' not in old:
            meta['metrics_knn'] = {k: old[k] for k in ('region', 'stack') if k in old}
        meta['metrics'] = {**old, **m, 'renderer': 'splat'}
        tmp = d / f'.meta.{os.getpid()}.json'
        tmp.write_text(json.dumps(meta, indent=1))
        os.replace(tmp, f)
        n_done += 1
        if n_done % 200 == 0:
            print(f'{n_done:,} re-evaluated ({(time.time() - t0) / n_done:.2f} s each), {n_skip:,} skipped, '
                  f'{n_fail} failed', flush=True)
    print(f'done: {n_done:,} re-evaluated, {n_skip:,} skipped, {n_fail} failed in {(time.time() - t0) / 60:.1f} min',
          flush=True)


def summarize(a):
    import pandas as pd
    out = Path(a.out)
    rows = []
    for f in sorted(out.glob('*/meta.json')):
        mt = json.loads(f.read_text())
        rows.append({'subject': mt['subject'], 'psnr_region': mt['metrics']['region']['psnr'],
                     'ssim_region': mt['metrics']['region']['ssim'], 'mae_region': mt['metrics']['region']['mae'],
                     'n_slices': mt['source']['n_slices'],
                     'region_voxels': mt['metrics']['region']['n_voxels'],
                     'fit_seconds': mt['timing']['fit_seconds'], 'gpu': mt['compute']['gpu'],
                     'host': mt['compute']['host'], 'finished': mt['finished']})
    df = pd.DataFrame(rows)
    failed = sorted((out / '_control' / 'failed').glob('*.txt'))
    n_all = len(candidates(argparse.Namespace(root=json.loads((out / 'config.json').read_text())['source'],
                                              subjects=None, n=0))) if (out / 'config.json').exists() else None
    if len(df):
        df.to_csv(out / 'index.csv', index=False)
        print(df[['psnr_region', 'ssim_region', 'mae_region', 'fit_seconds']].describe().round(3).to_string())
        print(df.groupby('gpu').fit_seconds.agg(['size', 'median']).round(1).to_string())
    claims = list((out / '_control' / 'queue').glob('*'))
    print(f"\n{len(df):,} fitted of {n_all if n_all is not None else '?':,}, {len(failed)} failed, "
          f"{len(claims)} in progress -> {out / 'index.csv'}")
    for f in failed[:10]:
        print(f'  {f.stem}: {f.read_text().strip().splitlines()[-1]}')


VERSIONS: dict = {}
a_worker = ''
EXIT_RESTART = 75          # run's exit code after --max-fits subjects: more may remain, start the worker again

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest='cmd', required=True)
    r = sp.add_parser('run')
    r.add_argument('--root', default='data/worldspace_preprocess/sa_la_lowmotion')
    r.add_argument('--out', required=True)
    r.add_argument('--K', type=int, default=1024, help='number of Gaussians')
    r.add_argument('--render', default='mean', choices=('mean', 'additive'))
    r.add_argument('--no-psf', dest='psf', action='store_false')
    r.add_argument('--no-region', dest='region', action='store_false',
                   help='fit every voxel of the stack instead of the SAX_region ones only')
    r.add_argument('--frame', type=int, default=0)
    r.add_argument('--steps', type=int, default=0, help='optimisation steps (0 = the TrainConfig default)')
    r.add_argument('--n', type=int, default=0, help='the first n subjects (sorted by eid; 0 = all)')
    r.add_argument('--subjects', nargs='*', default=None)
    r.add_argument('--split', choices=('train', 'val', 'test'), default=None,
                   help='only the subjects of <root>/<split>_subjects.txt (default: every subject folder)')
    r.add_argument('--trainer', choices=('voxel', 'splat'), default='voxel',
                   help='voxel: train.py (K nearest per voxel); splat: train_splat.py (whole slices). Default: %(default)s')
    r.add_argument('--set', action='append', default=[], metavar='FIELD=VALUE',
                   help='any other TrainConfig / SplatConfig field (repeatable), e.g. --set lr_scale=1.5')
    r.add_argument('--worker-id', default=f'{socket.gethostname()}-{os.getpid()}')
    r.add_argument('--time-budget', type=float, default=0, help='seconds; claim no new subject after (0 = none)')
    r.add_argument('--stale-min', type=float, default=20.0, help='claims without heartbeat for this long are retaken')
    r.add_argument('--max-fits', type=int, default=0,
                   help='exit with code 75 after this many subjects (0 = no limit), to be restarted by the caller: '
                        'the process host memory grows by ~6-15 MB per fit (compiled kernels of the per-subject '
                        'recompiles), ~32 GB after ~4000 fits on 2026-11-15')
    r.add_argument('--device', default='cuda')
    r.add_argument('--seed', type=int, default=0)
    r.add_argument('--overwrite', action='store_true', help='delete the dataset in --out (and do nothing else)')
    s = sp.add_parser('summarize'); s.add_argument('--out', required=True)
    e = sp.add_parser('reeval', help='recompute the former K-nearest metrics of meta.json (every Gaussian splatted)')
    e.add_argument('--out', required=True)
    e.add_argument('--root', default=None, help='the source data (default: config.json source)')
    e.add_argument('--shard', default='0/1', help='i/n: every n-th subject from the i-th. Default: %(default)s')
    e.add_argument('--device', default='cuda')
    e.add_argument('--force', action='store_true', help='also subjects already re-evaluated')
    a = p.parse_args()
    if a.cmd == 'run' and a.overwrite:
        clear(Path(a.out))
        print(f'cleared {a.out}')
    elif a.cmd == 'run':
        sys.exit(run(a))
    elif a.cmd == 'reeval':
        reeval(a)
    else:
        summarize(a)
