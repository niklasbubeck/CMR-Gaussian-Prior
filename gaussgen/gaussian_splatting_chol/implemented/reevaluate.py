"""
Re-evaluate finished fit.py runs from their saved Gaussians (<subject>/gaussians.npz) with the current evaluation
renderer (render.py, default method splat: every Gaussian splatted onto each plane) -- no refitting. For runs evaluated
before 2026-11-15 with the truncated K-nearest renderer (k = SplatConfig.K = 256), which under-reported dense / additive
fits (README: Evaluation renderer).

Per run (its config.json: data, hold-out, metrics, FID / KID settings, PSF, render mode) and finished subject (DONE at
the run's --steps): the subject's final-step evaluation is recomputed with cardiac_eval.evaluation.Evaluator, as
fit.py's on_eval does at the last step, and replaces that row of <subject>/log_eval.csv (the earlier steps keep their
values) and <subject>/features_final.pt; then the cohort statistics (cardiac_eval.cohort.aggregate: metrics*.csv,
cohort_summary.csv, learning_curves.png) are rewritten. Montages and W&B are not touched.

Kept: the first time a run is re-evaluated, the former files are copied to <name>_<tag>.<ext> (tag: --backup-tag,
default knn256) -- log_eval.csv and features_final.pt per subject, metrics.csv, metrics_subjects.csv and
cohort_summary.csv per run. Resumable: a re-evaluated subject has <subject>/reeval.json (skipped unless --force);
the run gets reeval.json once all its finished subjects are done.

Usage: python -m gaussgen.gaussian_splatting_chol.implemented.reevaluate RUN_DIR [RUN_DIR ...] [--data-dir DIR]
         [--eval-render splat|knn] [--eval-k 2048] [--force]
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cardiac_eval import cohort, files
from cardiac_eval.evaluation import Evaluator, make_extractors
from cardiac_eval.sax import SaxSet, parse_la_views

from .render import LEGACY_K, METHODS, GaussianSet, psf_of, renderer

MARK = "reeval.json"


def _commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10,
                              cwd=Path(__file__).parent).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _backup(p: Path, tag: str) -> None:
    """p copied to <stem>_<tag><suffix> once (never overwritten)."""
    b = p.with_name(f"{p.stem}_{tag}{p.suffix}")
    if p.exists() and not b.exists():
        shutil.copy2(p, b)


def reevaluate_run(run_dir: Path, a, device) -> None:
    cfg = json.loads((run_dir / "config.json").read_text())
    args = argparse.Namespace(**cfg["args"])
    if a.data_dir:
        args.data_dir = a.data_dir
    tc = cfg["train_config"]
    additive = bool(tc.get("additive", False))
    psf = psf_of(tc)
    want = [m.strip() for m in args.metrics.split(",") if m.strip()]
    ids = list(args.ids)
    done = [sid for sid in ids if cohort.done_step(run_dir / sid) == args.steps]
    todo = [sid for sid in done if a.force or not (run_dir / sid / MARK).exists()]
    print(f"{run_dir}: {len(done)} of {len(ids)} subjects finished, {len(todo)} to re-evaluate "
          f"({'additive' if additive else 'pou'}, {tc.get('num_gaussians')} Gaussians, hold-out {args.holdout_every}, "
          f"renderer {a.eval_render})", flush=True)
    for name in ("metrics.csv", "metrics_subjects.csv", "cohort_summary.csv"):
        _backup(run_dir / name, a.backup_tag)
    extractors = make_extractors(args, device) or None
    lpips_net = None
    for i, sid in enumerate(todo):
        t0 = time.perf_counter()
        sd = run_dir / sid
        z = np.load(sd / "gaussians.npz")
        gs = GaussianSet.from_cholesky(z["mus"], z["L"], z["intensities"], additive, device)
        sax = SaxSet(args.data_dir, [sid], "ed", str(device), 4, la_views=parse_la_views(args.la_views))
        ev = Evaluator(sax, args.holdout_every, want, device, args.eval_frame_stride, args.fid_frame_stride,
                       args.fid_batch, args.kid_subsets, args.kid_subset_size, args.seed, extractors,
                       lpips_net=lpips_net)
        lpips_net = ev.lpips or lpips_net
        summary, _ = ev(renderer(gs, psf=psf, method=a.eval_render, k=a.eval_k), distances=False)
        for name in ("log_eval.csv", cohort.FEATURES):
            _backup(sd / name, a.backup_tag)
        if ev.extractors:
            files.atomic_save(cohort.feature_record(ev), sd / cohort.FEATURES)
        log = pd.read_csv(sd / "log_eval.csv")
        final = log["step"] == args.steps
        if not final.any():
            raise RuntimeError(f"{sd / 'log_eval.csv'}: no row of the final step {args.steps}")
        for k, v in summary.items():
            if k not in log.columns:
                log[k] = np.nan
            log.loc[final, k] = v
        tmp = sd / "log_eval.csv.tmp"
        log.to_csv(tmp, index=False)
        tmp.replace(sd / "log_eval.csv")
        (sd / MARK).write_text(json.dumps(dict(renderer=a.eval_render, k=a.eval_k if a.eval_render == "knn" else None,
                                               step=args.steps, backup_tag=a.backup_tag, commit=_commit(),
                                               time=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1))
        print(f"  [{i + 1}/{len(todo)}] {sid}: " + "  ".join(f"{k} {summary[k]:.4g}" for k in
              ("psnr", "psnr_holdout", "psnr_la") if k in summary) + f" ({time.perf_counter() - t0:.1f} s)",
              flush=True)
        del gs, sax, ev
    summary = cohort.aggregate(run_dir, ids, args, f"{cfg.get('baseline', '')} cohort: {run_dir.parent.name}/"
                                                   f"{run_dir.name} (re-evaluated, {a.eval_render})")
    print(f"  cohort: {cohort.describe(summary)}", flush=True)
    if all((run_dir / sid / MARK).exists() for sid in done):
        (run_dir / MARK).write_text(json.dumps(dict(renderer=a.eval_render, subjects=len(done), commit=_commit(),
                                                    backup_tag=a.backup_tag,
                                                    time=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path, help="fit.py run directories (containing config.json)")
    ap.add_argument("--data-dir", default=None, help="Default: the run's own (config.json)")
    ap.add_argument("--eval-render", choices=METHODS, default="splat", help="Default: %(default)s")
    ap.add_argument("--eval-k", type=int, default=LEGACY_K, help="--eval-render knn only. Default: %(default)s")
    ap.add_argument("--backup-tag", default="knn256",
                    help="Suffix of the copies of the former files (made once). Default: %(default)s")
    ap.add_argument("--force", action="store_true", help="Re-evaluate subjects that already have reeval.json")
    a = ap.parse_args(argv)
    device = torch.device("cuda")
    for run_dir in a.runs:
        reevaluate_run(run_dir, a, device)


if __name__ == "__main__":
    main()
