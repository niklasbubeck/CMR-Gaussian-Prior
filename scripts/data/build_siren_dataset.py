"""Fit a SIREN to every subject's SAX stack (one per subject, from scratch): the SIREN counterpart of the Gaussian
training-set representations (build_gaussian_dataset.py), with the single-subject SIREN recipe of the compression
study (implicit_baselines/single_subject, shared/per_subject.py: the same network, initialisation, PSF forward model,
voxel draws, optimiser and lr schedule) -- the val / test runs' settings unless overridden: 10k steps, 8192 region
voxels x 16 PSF samples per step, Adam lr 1e-3, 50-step warm-up, exponential decay to 1e-5, ED frame, no hold-out;
width 24 / 49 / 100 = 3 / 12 / 50 % (2560 / 10240 / 40960 parameters).

The worker loop, claim queue, failure records, --max-fits restarts, `summarize` and the metrics are
build_gaussian_dataset.py's (its docstring); only the fit and what is stored differ. Layout of --out:
    config.json               the dataset's settings (every worker checks them)
    <eid>/siren.pt            the final network: model (state dict), model_config, coords (normalisation), psf,
                              frames, step, train_seconds -- a per-subject checkpoint's keys (per_subject.py), so
                              --init-checkpoint / the renderers load it as they load checkpoints/step_<s>.pt
    <eid>/meta.json           source geometry, settings, final metrics (build_gaussian_dataset.metrics: PSNR / MSE /
                              MAE / max error / SSIM / per-slice PSNR over the fitted region and the whole stack, every
                              SAX slice rendered through the training PSF -- 16 Monte Carlo samples per pixel), loss
                              curve (200 points), timing, GPU / host / Slurm job, software versions
    index.csv, _control/      as build_gaussian_dataset.py
No intermediate checkpoints, evaluations or plots.

    python scripts/data/build_siren_dataset.py run --root <data dir> --split train --out <dir> --width 49 \\
        --compr-label 12 [--steps 10000] [--worker-id ...] [--max-fits N]
    python scripts/data/build_siren_dataset.py run ... --subjects-file <ids.txt>     # only those (e.g. the 1k cohort)
    python scripts/data/build_siren_dataset.py summarize --out <dir>
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(REPO))
import build_gaussian_dataset as bgd  # noqa: E402

from cardiac_eval import psf as psf_lib, subjects as subjects_lib  # noqa: E402
from cardiac_eval.sax import SaxSet  # noqa: E402
from implicit_baselines.shared import coords, evaluation, per_subject as ps, render, runtime  # noqa: E402
from implicit_baselines.shared.sampler import VoxelSampler  # noqa: E402

_CTX: dict = {}


def recipe_args(a) -> argparse.Namespace:
    """The single-subject loop's arguments for these settings (its parser's defaults otherwise)."""
    spec = ps.load_spec("single_subject")
    argv = ["--data-dir", str(a.root), "--width", str(a.width), "--steps", str(a.steps), "--points", str(a.points),
            "--psf-samples", str(a.psf_samples), "--lr", str(a.lr), "--lr-schedule", "exponential",
            "--lr-min-factor", str(a.lr_min_factor), "--warmup-steps", str(a.warmup_steps), "--frames", "ed",
            "--holdout", "none", "--seed", str(a.seed), "--wandb", "disabled", "--workers", "2"]
    args = ps.build_parser(spec).parse_args(argv)
    spec.resolve_defaults(args, {})
    return args


def context(a) -> dict:
    """The process's shared settings and the one network (re-initialised per subject: compiled once)."""
    if not _CTX:
        spec = ps.load_spec("single_subject")
        args = recipe_args(a)
        device = torch.device(a.device)
        amp_dtype, use_scaler, precision = runtime.setup_precision(args.precision, spec.activation(args))
        cfg = spec.model_config(args, {})
        model = spec.build_model(cfg, device)
        _CTX.update(spec=spec, args=args, device=device, amp_dtype=amp_dtype, use_scaler=use_scaler,
                    precision=precision, cfg=cfg, model=model, fwd=runtime.maybe_compile(model, args.compile, device),
                    norm=coords.CoordNorm(float(subjects_lib.prep_config(args.data_dir)["prep"]["crop_radius_mm"])),
                    psf=psf_lib.from_args(args))
    return _CTX


def settings(a) -> dict:
    """config.json: everything that makes two fits of this dataset comparable."""
    from dataclasses import asdict
    c = context(a)
    args = c["args"]
    keys = ("steps", "points", "psf_samples", "lr", "lr_schedule", "lr_min_factor", "warmup_steps", "seed",
            "frames", "loss", "clip_grad", "optimizer", "precision", "compile")
    return {'fitter': 'implicit_baselines/single_subject (SIREN, per_subject.py recipe)',
            'train_config': {k: getattr(args, k, None) for k in keys},
            'builder': {'width': a.width, 'compr_label': a.compr_label, 'split': a.split, 'region': True,
                        'image': 'SAX.nii.gz', 'region_file': 'SAX_region.nii.gz', 'intensity': 'uint8 / 255'},
            'model': asdict(c["cfg"]), 'n_params': sum(p.numel() for p in c["model"].parameters()),
            'coords': c["norm"].to_dict(), 'psf': psf_lib.to_dict(c["psf"]), 'source': str(Path(a.root).resolve())}


@torch.no_grad()
def render_stack(model, sax, c) -> np.ndarray:
    """Every voxel of the SAX stack (X, Y, S), each SAX slice rendered over its whole grid through the training PSF
    (shared/render.py render_plane: 16 Monte Carlo offsets per pixel, fixed per plane)."""
    out = []
    for p in sax.planes(0):
        full = dict(p, mask=torch.ones_like(p["mask"]))
        out.append(render.render_plane(model, sax, full, [0], psf=c["psf"], norm=c["norm"], device=c["device"],
                                       amp_dtype=c["amp_dtype"])[0].float().cpu().numpy())
    return np.stack(out, -1)


def fit_one(sid: str, a, out: Path, device: torch.device) -> dict:
    c = context(a)
    spec, args, model = c["spec"], c["args"], c["model"]
    t_all, started = time.time(), bgd.now()
    d = Path(a.root) / sid
    torch.manual_seed(args.seed)                          # as per_subject.fit_subject: the same initial network
    sax = SaxSet(args.data_dir, [sid], args.frames, args.data_device, args.workers)
    model.load_state_dict(spec.build_model(c["cfg"], device).state_dict())   # the compiled module, re-initialised
    model.train()
    opts = spec.build_optimizers(model, args, device)
    scheds = [torch.optim.lr_scheduler.LambdaLR(o, runtime.lr_factor(args, args.steps)) for o in opts]
    scaler = torch.amp.GradScaler(device.type, enabled=c["use_scaler"])
    sampler = VoxelSampler(sax, 0, args.points, psf=c["psf"], norm=c["norm"], device=device, seed=args.seed,
                           holdout=evaluation.held_out("none"), start_step=0)
    params = list(model.parameters())
    stats = torch.empty(args.steps, 3, device=device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for step in range(args.steps):
        stats[step] = ps.train_step(c["fwd"], params, sampler.next(), opts, scheds, scaler, args.loss,
                                    c["amp_dtype"], device, args.clip_grad, c["psf"].k, None)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    fit_seconds = time.perf_counter() - t0
    sampler.close()

    model.eval()
    pred = render_stack(model, sax, c)
    gt = np.stack([sax.image(0, k, [0])[0].float().cpu().numpy() for k in range(sax.n_slices(0))], -1)
    region = np.stack([sax.mask(0, k).cpu().numpy() for k in range(sax.n_slices(0))], -1).astype(bool)
    m = bgd.metrics(pred, gt, region)
    loss = stats[:, 0].cpu().numpy()
    every = max(1, len(loss) // 200)
    im = nib.load(d / "SAX.nii.gz")
    j = json.loads((d / "SAX_centre.json").read_text()) if (d / "SAX_centre.json").exists() else {}
    state = dict(step=args.steps, train_seconds=fit_seconds, subject=sid, holdout_every="none",
                 baseline=spec.baseline, model_config=bgd.asdict(c["cfg"]),
                 model={k: v.detach().cpu() for k, v in model.state_dict().items()},
                 coords=c["norm"].to_dict(), psf=psf_lib.to_dict(c["psf"]), frames=args.frames)
    meta = {
        'subject': sid, 'status': 'done', 'started': started, 'finished': bgd.now(),
        'source': {'dir': str(d.resolve()), 'image': 'SAX.nii.gz', 'region': 'SAX_region.nii.gz',
                   'shape': [int(s) for s in im.shape], 'zooms': [round(float(z), 5) for z in im.header.get_zooms()],
                   'frame': 0, 'n_slices': int(sax.n_slices(0)), 'affine': im.affine.tolist(),
                   'preprocessing_version': j.get('version'), 'centre_method': j.get('centre', {}).get('method')},
        'settings': {k: v for k, v in settings(a).items() if k in ('train_config', 'builder', 'model', 'n_params')},
        'siren': {'file': 'siren.pt', 'width': c["cfg"].width, 'depth': c["cfg"].depth,
                  'n_params': sum(p.numel() for p in params)},
        'metrics': {**m, 'renderer': 'psf_mc16', 'final_loss': float(np.mean(loss[-50:]))},
        'loss_curve': {'step': list(range(0, len(loss), every)), 'loss': [round(float(v), 7) for v in loss[::every]]},
        'timing': {'fit_seconds': round(fit_seconds, 2), 'total_seconds': round(time.time() - t_all, 2)},
        'compute': {'host': socket.gethostname(), 'gpu': torch.cuda.get_device_name(device),
                    'peak_gpu_mem_gb': round(torch.cuda.max_memory_allocated(device) / 2 ** 30, 3),
                    'worker': a.worker_id, 'slurm_job': os.environ.get('SLURM_JOB_ID'),
                    'slurm_array': (f"{os.environ['SLURM_ARRAY_JOB_ID']}_{os.environ.get('SLURM_ARRAY_TASK_ID')}"
                                    if 'SLURM_ARRAY_JOB_ID' in os.environ else None)},
        'software': bgd.VERSIONS,
    }
    tmp = out / '_control' / 'tmp' / f'{sid}.{socket.gethostname()}.{os.getpid()}'   # appears in one rename, complete
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    torch.save(state, tmp / 'siren.pt')
    (tmp / 'meta.json').write_text(json.dumps(meta, indent=1))
    dst = out / sid
    if dst.exists():
        shutil.rmtree(dst)
    os.rename(tmp, dst)
    del sax, sampler, opts, scheds
    return meta


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest='cmd', required=True)
    r = sp.add_parser('run')
    r.add_argument('--root', required=True, help='the preprocessed data directory (<root>/<eid>/SAX.nii.gz)')
    r.add_argument('--out', required=True)
    r.add_argument('--width', type=int, required=True, help='SIREN width (depth 5): 24 / 49 / 100 = 3 / 12 / 50 %%')
    r.add_argument('--compr-label', default=None, help='recorded in config.json (e.g. 12)')
    r.add_argument('--steps', type=int, default=10000)
    r.add_argument('--points', type=int, default=8192)
    r.add_argument('--psf-samples', type=int, default=16)
    r.add_argument('--lr', type=float, default=1e-3)
    r.add_argument('--lr-min-factor', type=float, default=0.01)
    r.add_argument('--warmup-steps', type=int, default=50)
    r.add_argument('--n', type=int, default=0, help='the first n subjects (sorted by eid; 0 = all)')
    r.add_argument('--subjects', nargs='*', default=None)
    r.add_argument('--split', choices=('train', 'val', 'test'), default=None)
    r.add_argument('--subjects-file', default=None,
                   help='only the IDs listed in this file (one per line), e.g. the 1k cohort sa_la_lowmotion1400/'
                        'train_subjects.txt -- a subset of --split; not part of the dataset settings, so one '
                        'dataset can be filled in stages (1k first, the rest later)')
    r.add_argument('--worker-id', default=f'{socket.gethostname()}-{os.getpid()}')
    r.add_argument('--time-budget', type=float, default=0, help='seconds; claim no new subject after (0 = none)')
    r.add_argument('--stale-min', type=float, default=20.0, help='claims without heartbeat for this long are retaken')
    r.add_argument('--max-fits', type=int, default=0, help='exit with code 75 after this many subjects (restart)')
    r.add_argument('--device', default='cuda')
    r.add_argument('--seed', type=int, default=0)
    r.add_argument('--overwrite', action='store_true', help='delete the dataset in --out (and do nothing else)')
    s = sp.add_parser('summarize')
    s.add_argument('--out', required=True)
    a = p.parse_args()
    if a.cmd == 'run' and a.overwrite:
        bgd.clear(Path(a.out))
        print(f'cleared {a.out}')
    elif a.cmd == 'run':
        if a.subjects_file:
            wanted = sorted(ln.strip() for ln in Path(a.subjects_file).read_text().splitlines() if ln.strip())
            if a.split:                                   # must be subjects of the split (and of --root)
                pool = set((Path(a.root) / f'{a.split}_subjects.txt').read_text().split())
                missing = [s for s in wanted if s not in pool]
                if missing:
                    raise SystemExit(f'--subjects-file: {len(missing)} IDs not in {a.split}_subjects.txt, '
                                     f'e.g. {missing[:3]}')
            a.subjects = wanted
        sys.exit(bgd.run(a, fit=fit_one, settings_of=settings))
    else:
        bgd.summarize(a)
