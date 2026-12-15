"""
The cohort statistics of a per-subject run (one fit per subject, e.g. implicit_baselines/shared/per_subject.py:
single_subject/ fits its subjects one after another): the per-subject logs
<subject>/log_eval.csv and log_train.csv summarised over the subjects, rewritten after every finished subject (so a
partial cohort has them too) and at the end.

  metrics_subjects.csv   every evaluation row of every subject (subject, step, train_seconds, metrics)
  metrics.csv            per evaluation step: n_subjects and <metric>_{mean,std,min,median,max} over the subjects
                         evaluated at that step, for every per-subject metric (psnr, ssim, psnr_holdout, psnr_la and
                         per view, ssim_la) and the optimisation time train_seconds
  metrics_train.csv      per logged step: n_subjects, loss_mean / loss_std and psnr_mean / psnr_std -- the mean and std
                         over the subjects of each subject's training loss and batch PSNR there
  cohort_summary.csv     the finished subjects at the final step (--steps), one row per metric: statistic
                         "over subjects" with n, mean, std, min, median, max; and, statistic "pooled", FID / KID of the
                         rendered recon / holdout / interp planes of all of them against all their real SAX slices (as
                         the fine-tuning scripts compute them over their subjects) in the mean column, with kid_<set>_std
                         the std over KID subsets. The per-subject FID / KID of log_eval.csv (a subject's ~10 slices)
                         are not summarised.
  metrics_pooled.csv     FID / KID pooled over the finished subjects at every checkpoint step (per-subject runs: every
                         evaluation step; older runs: 0, 16, 32, ... and the final step), recomputed from the saved
                         checkpoints when the whole cohort is finished (the method's: implicit_baselines/shared/cohort.py
                         pooled_checkpoint_metrics, or later python -m implicit_baselines.shared.per_subject pooled
                         RUN_DIR) -- no features are stored
  learning_curves.png    the cohort curves (cardiac_eval/curves.py plot_cohort), with the pooled FID / KID when present

The pooled FID / KID of cohort_summary.csv come from each finished subject's features at the final step,
<subject>/features_final.pt (feature_record, written by the fitting loop, e.g. implicit_baselines/shared/per_subject.py: per extractor (--fid-extractors) the
rendered images per set and the real references, float16; older runs: inception_final.pt). The la set (the 2ch / 3ch /
4ch views together) is compared with the real LA views, volume (3D extractors) with the real SAX stacks, every other
set with the real SAX slices (cardiac_eval.metrics.feature_distances).
"""
import json
import time
import warnings
from pathlib import Path

import pandas as pd
import torch

from . import curves, files, metrics as ce

STATS = ("mean", "std", "min", "median", "max")
FEATURES = "features_final.pt"
LEGACY_FEATURES = "inception_final.pt"                    # runs before cardiac_eval: Inception only, no tags
DONE = "DONE"


def done_step(subj_dir: Path) -> int | None:
    """The step a finished subject was trained to (its DONE marker), else None."""
    p = Path(subj_dir) / DONE
    if not p.exists():
        return None
    try:
        return int(json.loads(p.read_text())["step"])
    except (ValueError, KeyError, TypeError):
        return None


def mark_done(subj_dir: Path, step: int, train_seconds: float) -> None:
    (Path(subj_dir) / DONE).write_text(json.dumps(dict(step=step, train_seconds=train_seconds,
                                                       time=time.strftime("%Y-%m-%d %H:%M:%S"))))


def _logs(run_dir: Path, ids: list[str], name: str) -> pd.DataFrame | None:
    parts = []
    for sid in ids:
        p = Path(run_dir) / sid / name
        if p.exists() and p.stat().st_size:
            try:                                          # another shard may be appending to it right now
                df = pd.read_csv(p, on_bad_lines="skip")
            except (pd.errors.ParserError, pd.errors.EmptyDataError, OSError):
                continue
            if len(df) and "step" in df:
                # a resumed subject re-logs the steps after its last.pt: keep the latest row of each step
                parts.append(df.drop_duplicates("step", keep="last").assign(subject=sid))
    if not parts:
        return None
    df = pd.concat(parts, ignore_index=True)
    return df[["subject"] + [c for c in df.columns if c != "subject"]]


def _metric_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in ("subject", "step") and not c.startswith(("fid_", "kid_"))
            and pd.api.types.is_numeric_dtype(df[c]) and df[c].notna().any()]


def _per_step(df: pd.DataFrame, cols: list[str], stats=STATS) -> pd.DataFrame:
    g = df.groupby("step")
    out = g[cols].agg(list(stats))
    out.columns = [f"{c}_{s}" for c, s in out.columns]
    out.insert(0, "n_subjects", g["subject"].nunique())
    return out.reset_index()


def feature_record(ev) -> dict:
    """An Evaluator's last features and its references as one flat dict for torch.save: '<tag>|<set>' and
    '<tag>|ref_<sax|la|volume>' (tag: the extractor's, '' for the default Inception), float16 on the CPU."""
    out = {}
    for e in ev.extractors:
        for name, r in ev.refs_by[e.tag].items():
            if r is not None:
                out[f"{e.tag}|ref_{name}"] = r.half().cpu()
        for key, v in ev.features.get(e.tag, {}).items():
            out[f"{e.tag}|{key}"] = v.half().cpu()
    return out


def read_record(d: dict) -> tuple[dict, dict]:
    """feature_record's dict (or a legacy inception_final.pt: ref, ref_la, <set>) -> ({tag: {set: features}},
    {tag: {sax / la / volume: references}})."""
    feats, refs = {}, {}
    for k, v in d.items():
        tag, key = k.split("|", 1) if "|" in k else ("", k)
        if key.startswith("ref"):
            refs.setdefault(tag, {})[{"ref": "sax"}.get(key, key[4:])] = v.float()
        else:
            feats.setdefault(tag, {})[key] = v.float()
    return feats, refs


def _cat(parts: dict) -> dict:
    return {tag: {k: torch.cat(v) for k, v in d.items()} for tag, d in parts.items()}


def pooled_distances(run_dir: Path, ids: list[str], args) -> tuple[dict, int]:
    """FID / KID of the finished subjects' rendered images at the final step, pooled, per extractor, against all
    their real images (cardiac_eval.metrics.feature_distances); (metrics, number of subjects pooled)."""
    want = {m.strip() for m in args.metrics.split(",")} & {"fid", "kid"}
    if not want:
        return {}, 0
    feats, refs, n = {}, {}, 0
    for sid in ids:
        sd = Path(run_dir) / sid
        p = sd / FEATURES if (sd / FEATURES).exists() else sd / LEGACY_FEATURES
        if done_step(sd) != args.steps or not p.exists():
            continue
        f, r = read_record(torch.load(p, map_location="cpu", weights_only=True))
        for tag, d in f.items():
            for k, v in d.items():
                feats.setdefault(tag, {}).setdefault(k, []).append(v)
        for tag, d in r.items():
            for k, v in d.items():
                refs.setdefault(tag, {}).setdefault(k, []).append(v)
        n += 1
    if not n:
        return {}, 0
    feats, refs, out = _cat(feats), _cat(refs), {}
    for tag, f in feats.items():
        out.update(ce.feature_distances(f, refs.get(tag, {}), want, args.kid_subsets, args.kid_subset_size,
                                        args.seed, tag))
    return out, n


def aggregate(run_dir: Path, ids: list[str], args, title: str = "") -> pd.DataFrame | None:
    """Write metrics_subjects.csv, metrics.csv, metrics_train.csv, cohort_summary.csv and learning_curves.png of the
    cohort ids (module docstring); returns the summary (None before any evaluation, or on an error: the statistics
    never stop the training, and the next call rewrites them)."""
    try:
        return _aggregate(Path(run_dir), ids, args, title)
    except Exception as e:                                # noqa: BLE001
        warnings.warn(f"cohort statistics not written: {type(e).__name__}: {e}", stacklevel=2)
        return None


def _aggregate(run_dir: Path, ids: list[str], args, title: str) -> pd.DataFrame | None:
    tr = _logs(run_dir, ids, "log_train.csv")
    if tr is not None:
        cols = [c for c in ("loss_mean", "psnr_mean") if c in tr]
        t = _per_step(tr, cols, ("mean", "std"))
        t = t.rename(columns={f"{c}_mean": c for c in cols} | {f"{c}_std": c[:-5] + "_std" for c in cols})
        lrs = [c for c in tr.columns if c.startswith("lr") and pd.api.types.is_numeric_dtype(tr[c])]
        if lrs:                                           # the schedule (the same for every subject): its mean
            t = t.merge(_per_step(tr, lrs, ("mean",)).drop(columns="n_subjects")
                        .rename(columns={f"{c}_mean": c for c in lrs}), on="step", how="left")
        files.write_csv(t, run_dir / "metrics_train.csv")
    ev = _logs(run_dir, ids, "log_eval.csv")
    if ev is None:
        return None
    files.write_csv(ev, run_dir / "metrics_subjects.csv")
    cols = _metric_cols(ev)
    files.write_csv(_per_step(ev, cols), run_dir / "metrics.csv")

    done = [sid for sid in ids if done_step(run_dir / sid) == args.steps]
    final = ev[(ev["step"] == args.steps) & ev["subject"].isin(done)]
    rows = []
    for c in cols:
        v = final[c].dropna()
        rows.append(dict(metric=c, statistic="over subjects", n=len(v), **{s: getattr(v, s)() for s in STATS}))
    try:
        pooled, n = pooled_distances(run_dir, ids, args)
    except Exception as e:                                # noqa: BLE001 (statistics never stop the cohort)
        warnings.warn(f"pooled FID / KID not computed: {type(e).__name__}: {e}", stacklevel=2)
        pooled, n = {}, 0
    rows += [dict(metric=k, statistic="pooled", n=n, mean=v) for k, v in pooled.items()]
    summary = pd.DataFrame(rows, columns=["metric", "statistic", "n", *STATS])
    files.write_csv(summary, run_dir / "cohort_summary.csv")
    curves.plot_cohort(run_dir, title or f"single-subject cohort: {run_dir.parent.name}/{run_dir.name} "
                                          f"({len(done)} / {len(ids)} subjects done)")
    return summary


POOLED = "metrics_pooled.csv"


def pooled_complete(run_dir: Path, n_subjects: int, final_step: int) -> bool:
    """metrics_pooled.csv exists and covers all n_subjects up to final_step."""
    f = Path(run_dir) / POOLED
    if not f.exists():
        return False
    df = pd.read_csv(f)
    return len(df) > 0 and int(df["step"].max()) >= final_step and int(df["n_subjects"].min()) >= n_subjects


def describe(summary: pd.DataFrame | None, keys=("psnr", "ssim", "lpips", "psnr_holdout", "psnr_holdout_linear",
                                                    "psnr_la", "ssim_la", "lpips_la", "train_seconds", "fid_recon",
                                                    "fid_interp", "kid_interp")) -> str:
    if summary is None or not len(summary):
        return "no finished subjects yet"
    s = summary.set_index("metric")
    out = []
    for k in keys:
        if k in s.index and s.loc[k, "n"]:
            r = s.loc[k]
            out.append(f"{k} {r['mean']:.4g}" + (f" +- {r['std']:.3g} [{r['min']:.4g}, {r['max']:.4g}]"
                                                  if r["statistic"] == "over subjects" else " (pooled)"))
    return f"n = {int(s['n'].max())}: " + "; ".join(out)
