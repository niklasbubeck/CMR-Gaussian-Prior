"""
The cohort statistics of a per-subject run are the repository's shared ones (cardiac_eval/cohort.py, re-exported here:
metrics_subjects.csv, metrics.csv, metrics_train.csv, cohort_summary.csv, pooled FID / KID, DONE markers). This module
adds what needs the INR models: pooled_checkpoint_metrics, FID / KID pooled over the subjects at every checkpoint step,
recomputed by rebuilding each subject's network from its saved checkpoints (a per_subject.py Spec) and rendering it
with the Monte Carlo renderer (shared/render.py).
"""
import time
from pathlib import Path

import pandas as pd
import torch

from cardiac_eval import curves, files, metrics as ce
from cardiac_eval.cohort import *  # noqa: F401,F403  (the shared statistics, under the old names)
from cardiac_eval.cohort import POOLED, done_step

from . import evaluation


def checkpoint_steps(subj_dir: Path, final_step: int) -> dict[int, Path]:
    """{step: checkpoint} of a subject: checkpoints/step_<s>.pt and, for the final step, last.pt."""
    d = Path(subj_dir) / "checkpoints"
    out = {int(p.stem.split("_")[1]): p for p in d.glob("step_*.pt")}
    if (d / "last.pt").exists():
        out.setdefault(final_step, d / "last.pt")
    return out


def pooled_checkpoint_metrics(run_dir: Path, ids: list[str], args, spec, device, incep=None, workers: int = 4,
                              log=print, psf=None, norm=None) -> pd.DataFrame | None:
    """FID / KID pooled over the finished subjects at every checkpoint step they all have (and the final step), from
    the saved checkpoints -- nothing but the result is stored: per subject, every checkpoint's network renders the SAX
    planes, the planes halfway between them and the LA views through the PSF (the evaluation's fixed seeds, so the
    renders equal the training-time ones), their features (per extractor of args.fid_extractors; incep: extractors
    to reuse) are kept in memory, and per step the features of all subjects are compared with all their real images
    (cardiac_eval.metrics.feature_distances). Writes <run_dir>/metrics_pooled.csv (step, n_subjects,
    fid[_<extractor>]_<set>, kid[_<extractor>]_<set>[_std]) and redraws the cohort curves. args: the run's settings
    (config.json); spec: its shared/per_subject.py Spec (rebuilds the networks); psf / norm: the run's PSF and
    coordinate map (default: from args.psf / args.coord_norm, as config.json stores them). None without fid / kid in
    args.metrics or without finished subjects."""
    from . import coords, psf as psf_lib, render, runtime
    from .sax import SaxSet, parse_la_views
    want = {m.strip() for m in args.metrics.split(",")} & {"fid", "kid"}
    run_dir = Path(run_dir)
    done = [s for s in ids if (done_step(run_dir / s) or 0) >= args.steps]
    if not want or not done:
        return None
    per = {s: checkpoint_steps(run_dir / s, args.steps) for s in done}
    steps = sorted(set.intersection(*(set(c) for c in per.values())))
    device = torch.device(device)
    amp_dtype, _, _ = runtime.setup_precision(args.precision, spec.activation(args))
    psf = psf if psf is not None else psf_lib.PSF(**args.psf)
    norm = norm if norm is not None else coords.CoordNorm.from_dict(args.coord_norm)
    log(f"pooled FID / KID: {len(done)} subjects x {len(steps)} checkpoint steps ({', '.join(map(str, steps))})")
    t0 = time.perf_counter()
    feats, refs = {s: {} for s in steps}, {}
    for i, sid in enumerate(done):
        sax = SaxSet(args.data_dir, [sid], args.frames, getattr(args, "data_device", "cpu"), workers,
                     la_views=parse_la_views(getattr(args, "la_views", None)))
        ev = evaluation.Evaluator(sax, args.holdout_every, sorted(want), device, args.eval_frame_stride,
                                  args.fid_frame_stride, args.fid_batch, args.kid_subsets, args.kid_subset_size,
                                  args.seed, incep, getattr(args, "fid_extractors", None),
                                  getattr(args, "fid_extractor_weights", None))
        incep = ev.incep                                  # the same extractors for all subjects
        for tag, d in ev.refs_by.items():
            for k, v in d.items():
                if v is not None:
                    refs.setdefault(tag, {}).setdefault(k, []).append(v.half().cpu())
        for step in steps:
            ck = files.load_ckpt(per[sid][step], device)
            model = spec.build_model(spec.config_from_dict(ck["model_config"]), device)
            model.load_state_dict(ck["model"])
            model.eval()
            rend = render.renderer(lambda si, m=model: m, sax, psf=psf, norm=norm, device=device, amp_dtype=amp_dtype,
                                   chunk=args.eval_chunk)
            for tag, d in ev.plane_features(rend).items():
                for k, v in d.items():
                    feats[step].setdefault(tag, {}).setdefault(k, []).append(v.half().cpu())
        del sax, ev
        if (i + 1) % 10 == 0 or i + 1 == len(done):
            log(f"  {i + 1} / {len(done)} subjects ({time.perf_counter() - t0:.0f} s)")
    refs = {tag: {k: torch.cat(v).float() for k, v in d.items()} for tag, d in refs.items()}
    rows = []
    for step in steps:
        row = dict(step=step, n_subjects=len(done))
        for tag, d in feats[step].items():
            f = {k: torch.cat(v).float() for k, v in d.items()}
            row.update(ce.feature_distances(f, refs.get(tag, {}), want, args.kid_subsets, args.kid_subset_size,
                                            args.seed, tag))
        rows.append(row)
    df = pd.DataFrame(rows)
    files.write_csv(df, run_dir / POOLED)
    curves.plot_cohort(run_dir, f"single-subject cohort: {run_dir.parent.name}/{run_dir.name} ({len(done)} subjects)")
    log(f"pooled FID / KID written to {run_dir / POOLED} ({time.perf_counter() - t0:.0f} s)")
    return df
