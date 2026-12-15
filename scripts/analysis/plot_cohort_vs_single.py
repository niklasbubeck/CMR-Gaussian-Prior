"""
Cohort-based approaches (meta-learning, feature grid, Gaussian prior) against the single-subject baselines of the
compression study: one figure per approach x training cohort (100 / 1k / 10k subjects) x compression (3 / 12 / 50 %) x
fine-tuning protocol (split, hold-out), plus overview grids per approach and metric (cohort rows x compression
columns).

Per figure -- rows PSNR, SSIM, LPIPS, FID; columns the fitted SAX slices, the held-out SAX slices (with a hold-out)
and the long-axis views (never fitted) -- against the fine-tuning step (symlog x: step 0 = the checkpoint itself):
  * one line per training checkpoint of the cohort run (light -> dark with the training progress), labelled by the
    outer / optimisation step (step checkpoints: their own; epoch checkpoints: from log_train.csv, with the epoch): the mean over the fine-tuned subjects
    (all finetune_<split>_s<i>_n<n>_ho-<h> folders of a protocol are merged, e.g. one run per subject); FID: each
    run's metrics.csv value (pooled over the run's subjects, i.e. per subject for one-subject runs), averaged;
  * dashed: the single-subject references at the same compression, split and hold-out -- SIREN, Gauss PoU, Gauss
    additive (and their random-init variants, gauss_*_randinit, when present) -- over the SAME subjects: PSNR / SSIM / LPIPS from <subject>/log_eval.csv along their steps; FID only
    at their last step, per subject from <subject>/features_final.pt (marker), averaged;
  * dotted (held-out column): the linear interpolation of the kept neighbours.

Layout read (the compression study's):
  single-subject  <single-root>/single_subject/{siren,gauss_pou,gauss_additive}/compr_<C>/
                  {<split>_c<C>_ho-<h> (SIREN), <split>_ho-<h> (Gaussians)}/<subject>/{log_eval.csv,features_final.pt}
  cohort runs     <cohort-root>/{metalearn,feat_grid_cohort,gauss_prior}/compr_<C>/<cohort>_c<C>[_<tag>]/
                  (config.json, log_train.csv, finetune_*/{metrics.csv,metrics_subjects.csv}) -- the main runs are to
                  be stored under the compression-study root as well (the default); the preliminary meta-learning
                  run lives in the cluster home: --cohort-root ~/results/GS_prior
Output: <out>/<approach>/<run>_<split>_ho-<h><v>.png and <out>/<approach>_overview_<metric>_<split>_ho-<h><v>.png
(default out: <cohort-root>/figures/cohort_vs_single), four variants <v> each (--x, --xscale):
  ""            against the fine-tuning step, symmetric-log x
  _time         against the fine-tuning time (log_eval.csv train_seconds, mean over subjects; optimisation only,
                without evaluation), symmetric-log x
  _linx         step, linear x
  _time_linx    time, linear x
Fit times are A40 times (hardware.REFERENCE_GPU, cardiac_eval/hardware.py): a subject whose hardware.json says it ran
on another GPU gets, at each step, the mean train_seconds of the A40 val run of its time reference (TIME_REFERENCE:
the metalearn fine-tunes and every SIREN run -> the SIREN val run at the same compression and hold-out, hold-out none
as fallback; the per-step work is identical: 8192 points per step; the feature-grid fine-tunes -> the A40
no-hold-out fine-tunes of the same run and split) -- legend entries say "A40-mapped time". Subjects
without a record (runs before 2026-11-19 not backfilled) keep their measured time. The one-off warm-up of the first
steps (torch.compile, CUDA-graph capture, allocation: paid once per process, not per subject) is removed
(drop_warmup); the initialisation (time at step 0) is kept for the Gaussians' image-based init, zero for random
initialisations (FREE_INIT: pre-drawn random parameters copied in, as a SIREN's random weights).
The fine-tuning jobs (implicit_baselines/slurm/finetune*.sh) redraw the figures of their run at the end of every task
(--runs <run> --no-fid: implicit_baselines/slurm/common.sh cohort_figures).

Usage (python with pandas, matplotlib, torch; run from the repository root for the FID of the references):
  python scripts/analysis/plot_cohort_vs_single.py [--cohort-root DIR] [--single-root DIR] [--out DIR]
         [--runs RUN ...] [--x step time] [--xscale log linear] [--no-fid] [--no-overview]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from functools import lru_cache
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))            # repository root: cardiac_eval
from cardiac_eval import hardware  # noqa: E402

COMPRESSION_ROOT = Path("/path/to/compression_results")
APPROACHES = {"metalearn": "meta-learning (Reptile)",
              "feat_grid_cohort": "feature grid + shared decoder", "gauss_prior": "Gaussian prior"}
COHORTS = ("100", "1k", "10k")
COMPRESSIONS = ("3", "12", "50")
REFERENCES = (("siren", "SIREN", "{split}_c{C}_ho-{ho}", "#d1495b"),
              ("gauss_pou", "Gauss PoU", "{split}_ho-{ho}", "#00798c"),
              ("gauss_additive", "Gauss additive", "{split}_ho-{ho}", "#edae49"),
              ("gauss_pou_randinit", "Gauss PoU random init", "{split}_ho-{ho}", "#6a4c93"),       # only if present
              ("gauss_additive_randinit", "Gauss additive random init", "{split}_ho-{ho}", "#8c564b"))
# Fit-time reference per pipeline (a single-subject baseline of REFERENCES, timed on the A40 on the val split): runs on
# another GPU take its per-step A40 time. Pipelines without an entry keep their measured time (with a warning).
# SIBLING_REFERENCE pipelines (frozen decoder + per-subject grid: the same work per step at every checkpoint and
# hold-out) take it from the run's no-hold-out fine-tunes on the A40 (every checkpoint; the study runs those on the A40,
# the hold-outs on any GPU).
SIBLING_REFERENCE = {"feat_grid_cohort"}
TIME_REFERENCE = {"metalearn": "siren", "siren": "siren", "gauss_pou": "gauss_pou", "gauss_additive": "gauss_additive",
                  "gauss_pou_randinit": "gauss_pou_randinit", "gauss_additive_randinit": "gauss_additive_randinit"}
SINGLE_ROOT = COMPRESSION_ROOT     # --single-root (the A40 time references)
MAPPED = " [A40-mapped time]"
METRICS = (("psnr", "PSNR (dB)"), ("ssim", "SSIM"), ("lpips", "LPIPS"), ("fid", "FID"))
SETS = (("fitted", "fitted SAX slices", "", "recon"), ("holdout", "held-out SAX slices", "_holdout", "holdout"),
        ("la", "long-axis views", "_la", "la"))
XAXES = {"step": ("step", "fine-tuning step", ""),            # --x: x column, axis label, file-name suffix
         "time": ("train_seconds", "fine-tuning time (s, mean over subjects)", "_time")}
WITH_FID = True                    # --no-fid: skip the (CPU-heavy) per-subject FIDs of the references / single-loop runs
FT_NAME = re.compile(r"finetune_(?P<split>[a-z]+)_s\d+_n\d+_ho-(?P<ho>[a-z0-9]+)")
SS_NAME = re.compile(r"(?P<split>[a-z]+)_ho-(?P<ho>[a-z0-9]+)_(?:ep(?P<epoch>\d+)|s(?P<ostep>\d+))")  # finetune_single


def column(metric: str, s: tuple) -> str:
    """The column of a metric x set: psnr_holdout, ssim_la, fid_recon, ..."""
    return f"fid_{s[3]}" if metric == "fid" else f"{metric}{s[2]}"


def cohort_runs(cohort_root: Path, approach: str):
    """(compression, cohort, run dir) of every run of an approach: <root>/<approach>/compr_<C>/<cohort>_c<C>[_tag]."""
    for run in sorted((cohort_root / approach).glob("compr_*/*")):
        if (run / "config.json").exists():
            yield run.parent.name.removeprefix("compr_"), run.name.split("_")[0], run


def outer_steps(run: Path) -> dict[int, int]:
    """Training epoch -> optimisation (outer) step at its end, from log_train.csv (epoch 0: step 0)."""
    out = {0: 0}
    f = run / "log_train.csv"
    if f.exists():
        df = pd.read_csv(f, usecols=["epoch", "step"])
        out.update(dict(zip(df["epoch"].astype(int), df["step"].astype(int))))
    return out


def protocols(run: Path, which: str = "all") -> dict[tuple[str, str], list[Path]]:
    """{(split, hold-out): fine-tuning folders with results} of a run: the pipeline's own batched fine-tuning
    (finetune_<split>_s<i>_n<n>_ho-<h>/, one folder per subject range; which: batched / all) and the
    single-subject-loop fine-tuning (finetune_single/compr_<C>/<split>_ho-<h>_{ep<E>,s<step>}/, one folder per
    checkpoint (epoch checkpoints / outer-step checkpoints of meta_train.py --save-steps);
    slurm/finetune_single.sh; which: single / all)."""
    out = {}
    if which in ("batched", "all"):
        for ft in sorted(run.glob("finetune_*")):
            m = FT_NAME.fullmatch(ft.name)
            if m and (ft / "metrics_subjects.csv").exists():
                out.setdefault((m["split"], m["ho"]), []).append(ft)
    if which in ("single", "all"):
        for ft in sorted(run.glob("finetune_single/compr_*/*")):
            m = SS_NAME.fullmatch(ft.name)
            if m and any(ft.glob("*/log_eval.csv")):
                out.setdefault((m["split"], m["ho"]), []).append(ft)
    return out


@lru_cache(maxsize=None)
def a40_time(baseline: str, C: str, ho: str):
    """(steps, mean train_seconds) of the A40 val run of a single-subject baseline at compression C and hold-out ho
    (hold-out none as fallback); subjects recorded on another GPU are left out. None if no such run exists."""
    pattern = next(p for b, _, p, _ in REFERENCES if b == baseline)
    for h in dict.fromkeys((ho, "none")):
        d = SINGLE_ROOT / "single_subject" / baseline / f"compr_{C}" / pattern.format(split="val", C=C, ho=h)
        logs = [pd.read_csv(f).drop_duplicates("step", keep="last") for f in sorted(d.glob("*/log_eval.csv"))
                if hardware.on_reference(f.parent) is not False]
        logs = [g for g in logs if "train_seconds" in g]
        if logs:
            g = pd.concat(logs).groupby("step")["train_seconds"].mean()
            return g.index.to_numpy(float), g.to_numpy(float)
    return None


@lru_cache(maxsize=None)
def sibling_a40_time(folder: Path):
    """(steps, mean train_seconds) over the A40 subjects of the run's no-hold-out finetune_single folders of the same
    split (every checkpoint; SIBLING_REFERENCE pipelines). None if none ran on the A40."""
    m = SS_NAME.fullmatch(folder.name)
    logs = []
    for sib in sorted(folder.parent.glob(f"{m['split']}_ho-none_*")):
        if SS_NAME.fullmatch(sib.name):
            logs += [pd.read_csv(f).drop_duplicates("step", keep="last") for f in sorted(sib.glob("*/log_eval.csv"))
                     if hardware.on_reference(f.parent) is True]
    logs = [g for g in logs if "train_seconds" in g]
    if not logs:
        return None
    g = pd.concat(logs).groupby("step")["train_seconds"].mean()
    return g.index.to_numpy(float), g.to_numpy(float)


def to_a40(df: pd.DataFrame, subj_dir: Path, pipeline: str, C: str, ho: str) -> pd.DataFrame:
    """One subject's log_eval.csv rows with A40 fit times: unchanged if its hardware.json says A40 (or there is no
    record); else train_seconds from the pipeline's TIME_REFERENCE (or, SIBLING_REFERENCE, the run's A40 checkpoint)
    at the same steps (time_mapped = 1)."""
    df = df.assign(time_mapped=0.0)
    if hardware.on_reference(subj_dir) is not False or "train_seconds" not in df:
        return df
    if pipeline in SIBLING_REFERENCE:
        ref = sibling_a40_time(subj_dir.parent)
    else:
        ref = a40_time(TIME_REFERENCE[pipeline], C, ho) if pipeline in TIME_REFERENCE else None
    if ref is None:
        print(f"warning: {subj_dir} ran on {', '.join(sorted(set(hardware.gpus(subj_dir))))}, no A40 time reference "
              f"for {pipeline} c{C} ho-{ho}: measured time kept")
        return df
    return df.assign(train_seconds=np.interp(df["step"].to_numpy(float), *ref), time_mapped=1.0)


# Random initialisations count as free, as a SIREN's random weights: pre-drawn random Gaussians can be copied into the
# model. Their measured init time (~10 ms PoU, ~50 ms additive) only reflects this study's unstandardised data (the
# region, voxel spacing and slice count of each subject); on standardised data it would be a fixed copy, so showing it
# would mislead rather than inform. The image-based init depends on the image and stays counted.
FREE_INIT = ("gauss_pou_randinit", "gauss_additive_randinit")
WARM_STEP = 8          # from this step on the per-step cost is steady (Gaussians: compile, 3 eager steps, graph capture)


def drop_warmup(df: pd.DataFrame, free_init: bool = False) -> pd.DataFrame:
    """One subject's log_eval.csv rows with the one-off warm-up removed from train_seconds: the time at step 0 (the
    initialisation, e.g. the Gaussians' image-based init) is kept; steps < WARM_STEP get the subject's steady per-step
    cost (from WARM_STEP to its last step), later steps are shifted by the excess -- torch.compile, CUDA-graph capture,
    eager warm-up steps and first-step allocation, costs a process fitting a cohort would pay once, not per subject.
    free_init (random initialisations: FREE_INIT): the initialisation counts as zero too -- pre-drawn random
    parameters copied into the model, as a SIREN's random weights -- so the curve starts at t = 0."""
    if "train_seconds" not in df:
        return df
    t = df.set_index("step")["train_seconds"]
    last = int(t.index.max())
    if 0 not in t.index or WARM_STEP not in t.index or last <= WARM_STEP:
        return df
    t0, tw = t[0], t[WARM_STEP]
    rate = (t[last] - tw) / (last - WARM_STEP)
    excess = tw - t0 - WARM_STEP * rate
    s = df["step"].to_numpy(float)
    new = np.where(s >= WARM_STEP, df["train_seconds"].to_numpy(float) - excess, t0 + s * rate)
    if free_init:
        new = new - t0
    return df.assign(train_seconds=new)


def mapped_note(df: pd.DataFrame, x: str) -> str:
    return MAPPED if x == "time" and "time_mapped" in df and (df["time_mapped"] > 0).any() else ""


def load_single_loop(ft: Path) -> pd.DataFrame:
    """One finetune_single run (one checkpoint): every subject's log_eval.csv, with the checkpoint (train_epoch for an
    epoch checkpoint, else -1; outer_step for a step checkpoint, else -1), and the per-subject FIDs of its final
    rendering (features_final.pt) on the final-step rows."""
    m = SS_NAME.fullmatch(ft.name)
    epoch, ostep = (int(m["epoch"]), -1) if m["epoch"] is not None else (-1, int(m["ostep"]))
    pipeline, C = ft.parents[4].name, ft.parent.name.removeprefix("compr_")   # <approach>/compr_<C>/<run>/finetune_single/compr_<C>/<ft>
    parts = []
    for log in sorted(ft.glob("*/log_eval.csv")):
        df = pd.read_csv(log).drop_duplicates("step", keep="last").assign(subject=log.parent.name, train_epoch=epoch,
                                                                         outer_step=ostep)
        df = drop_warmup(to_a40(df, log.parent, pipeline, C, m["ho"]))
        feats = log.parent / "features_final.pt"
        if feats.exists() and WITH_FID:
            final = df["step"] == df["step"].max()
            for k, v in subject_fid(str(feats)).items():
                df.loc[final, k] = v
        parts.append(df)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def load_finetune(fts: list[Path]) -> pd.DataFrame:
    """Per subject, training epoch and fine-tuning step: the metrics of all folders of a protocol; FID columns from
    each batched folder's metrics.csv (pooled over its subjects -- per subject for one-subject runs), or per subject
    from features_final.pt for the single-subject-loop runs (final step only)."""
    parts = []
    for ft in fts:
        if SS_NAME.fullmatch(ft.name):
            parts.append(load_single_loop(ft))
            continue
        sub = pd.read_csv(ft / "metrics_subjects.csv", dtype={"subject": str})
        agg = pd.read_csv(ft / "metrics.csv") if (ft / "metrics.csv").exists() else None
        if agg is not None:
            fid = [c for c in agg.columns if c.startswith("fid_") and c not in sub.columns]
            if fid:
                sub = sub.merge(agg[["train_epoch", "step", *fid]], on=["train_epoch", "step"], how="left")
        parts.append(sub)
    df = pd.concat(parts, ignore_index=True)
    df["outer_step"] = df["outer_step"].fillna(-1).astype(int) if "outer_step" in df else -1
    return df.drop_duplicates(["train_epoch", "outer_step", "step", "subject"], keep="last")


@lru_cache(maxsize=None)
def subject_fid(path: str) -> dict:
    """FID of each image set of one single-subject run's final rendering (its features_final.pt) against its real
    images ({fid_recon, fid_holdout, fid_holdout_linear, fid_interp, fid_la}; default Inception extractor)."""
    import torch
    from cardiac_eval.cohort import read_record
    from cardiac_eval.metrics import feature_distances
    feats, refs = read_record(torch.load(path, map_location="cpu", weights_only=True))
    if "" not in feats:
        return {}
    return {k: float(v) for k, v in feature_distances(feats[""], refs.get("", {}), {"fid"}).items()}


def references(single_root: Path, C: str, split: str, ho: str, subjects: list[str]) -> dict:
    """{label: (per-step means of log_eval.csv over the subjects found, final FIDs {column: mean}, n, colour)} of the
    single-subject runs at compression C, split and hold-out, over `subjects` only."""
    out = {}
    for name, label, pattern, colour in REFERENCES:
        d = single_root / "single_subject" / name / f"compr_{C}" / pattern.format(split=split, C=C, ho=ho)
        logs = [drop_warmup(to_a40(pd.read_csv(d / s / "log_eval.csv").assign(subject=s), d / s, name, C, ho),
                            free_init=name in FREE_INIT)
                for s in subjects
                if (d / s / "log_eval.csv").exists()]
        if not logs:
            continue
        df = pd.concat(logs).drop_duplicates(["subject", "step"], keep="last")
        fids = [subject_fid(str(d / s / "features_final.pt")) for s in subjects
                if WITH_FID and (d / s / "features_final.pt").exists()]
        fid = pd.DataFrame([f for f in fids if f]).mean().to_dict() if any(fids) else {}
        out[label] = (df.groupby("step").mean(numeric_only=True).reset_index(), fid, len(logs), colour)
    return out


def finetune_summary(ft: Path) -> str:
    try:
        c = json.loads((ft / "config.json").read_text())
    except (OSError, json.JSONDecodeError):
        return ""
    c = c.get("args", c)
    how = "single-subject loop" if SS_NAME.fullmatch(ft.name) else "batched fine-tuning"
    return (f"{how}: {c.get('steps', '?')} steps x {c.get('points_per_subject') or c.get('points') or '?'} points, "
            f"lr {c.get('lr', '?')} {c.get('lr_schedule', '')} (min x{c.get('lr_min_factor', '')}, warm-up "
            f"{c.get('warmup_steps', '?')})")


def draw(ax, df: pd.DataFrame, col: str, steps: dict[int, int], refs: dict, legend: bool, x: str = "step",
         logx: bool = True) -> bool:
    """One panel: a line per checkpoint (mean over subjects), the references, the linear interpolation. x: "step"
    (fine-tuning step) or "time" (the mean over the subjects of log_eval.csv's train_seconds at each step, i.e. the
    pure optimisation time without evaluation)."""
    xc = XAXES[x][0]
    have = col in df and df[col].notna().any() and xc in df
    if not have:
        ax.text(0.5, 0.92, f"no {col if col in df else xc} in the fine-tuning results", ha="center", va="center", transform=ax.transAxes,
                color="0.5", fontsize=8)
    ckpts = []                     # (sort key, train_epoch, outer_step, label): step checkpoints by their outer step
    for e, o in (df[["train_epoch", "outer_step"]].drop_duplicates().itertuples(index=False) if have else []):
        e, o = int(e), int(o)
        s = o if o >= 0 else steps.get(e)
        label = f"step {o:,}" if o >= 0 else f"step {s:,} (epoch {e})" if s is not None else f"epoch {e}"
        ckpts.append((s if s is not None else e, e, o, label))
    cmap = plt.get_cmap("viridis_r")
    for i, (_, e, o, label) in enumerate(sorted(ckpts)):
        sel = df[(df["train_epoch"] == e) & (df["outer_step"] == o)]
        g = sel.groupby("step")[[col, xc]].mean()
        g = g.drop(columns="step", errors="ignore").reset_index().dropna(subset=[col])
        ax.plot(g[xc], g[col], color=cmap(0.15 + 0.8 * i / max(1, len(ckpts) - 1)), lw=1.3, marker=".", ms=3,
                label=label + mapped_note(sel, x))
    last = max(int(df["step"].max()), 10_000) if len(df) else 10_000
    for label, (r, fid, n, colour) in refs.items():
        if col.startswith("fid_"):
            if col in fid:
                at = last if x == "step" else (r[xc].max() if xc in r else None)
                if at is None:
                    continue
                ax.plot([at], [fid[col]], marker="X", ms=9, color=colour, ls="none", label=f"{label} (n={n}, final)")
        elif col in r and xc in r:
            ax.plot(r[xc], r[col], color=colour, ls="--", lw=1.6,
                    label=f"{label} single-subject (n={n}){mapped_note(r, x)}")
    lin = col.replace("_holdout", "_holdout_linear") if "_holdout" in col else None
    if lin:
        for label, (r, fid, n, colour) in list(refs.items())[:1]:
            v = fid.get(lin) if col.startswith("fid_") else (r[lin].mean() if lin in r else None)
            if v is not None:
                ax.axhline(v, color="0.35", ls=":", lw=1.3, label="linear interpolation")
    if logx:
        ax.set_xscale("symlog", linthresh=1)
    ax.grid(alpha=0.3)
    if legend:
        ax.legend(fontsize=6.5, loc="best")
    return have


def suffix(x: str, logx: bool) -> str:
    """File-name suffix of a figure variant: "" (step, log x), _time, _linx, _time_linx."""
    return XAXES[x][2] + ("" if logx else "_linx")


def save(fig, path: Path, dpi: int) -> Path:
    """Write via a temporary file + rename: the array tasks of a fine-tuning job redraw the same figures concurrently."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.png")
    fig.savefig(tmp, dpi=dpi)
    os.replace(tmp, path)
    plt.close(fig)
    return path


def plot_protocol(approach, C, cohort, run, split, ho, fts, single_root, out, variants) -> list[Path]:
    """The per-run figure of one protocol, once per variant (x-axis, log / linear x); the data are loaded once."""
    df = load_finetune(fts)
    subjects = sorted(df["subject"].unique())
    refs = references(single_root, C, split, ho, subjects)
    return [plot_variant(approach, C, cohort, run, split, ho, fts, df, subjects, refs, out, x, logx)
            for x, logx in variants]


def plot_variant(approach, C, cohort, run, split, ho, fts, df, subjects, refs, out, x, logx) -> Path:
    sets = [s for s in SETS if s[0] != "holdout" or ho != "none"]
    fig, axes = plt.subplots(len(METRICS), len(sets), figsize=(5.0 * len(sets), 3.6 * len(METRICS)), squeeze=False)
    steps = outer_steps(run)
    for i, (metric, mlabel) in enumerate(METRICS):
        for j, s in enumerate(sets):
            ax = axes[i, j]
            draw(ax, df, column(metric, s), steps, refs, legend=(i, j) == (0, len(sets) - 1), x=x, logx=logx)
            ax.set_title(f"{s[1]}: {mlabel}", fontsize=9)
            if i == len(METRICS) - 1:
                ax.set_xlabel(XAXES[x][1] + ("" if logx else ", linear axis"))
    fig.suptitle(f"{APPROACHES.get(approach, approach)} | {cohort} training subjects | {C} % compression | {split}, "
                 f"{len(subjects)} subjects" + (f" ({', '.join(subjects)})" if len(subjects) <= 8 else "")
                 + f", hold-out {ho}\n{finetune_summary(fts[0])}\n"
                 f"{run.parent.name}/{run.name}: {len(fts)} fine-tuning folder(s)", fontsize=9)
    fig.tight_layout()
    return save(fig, out / approach / f"{run.name}_{split}_ho-{ho}{suffix(x, logx)}.png", dpi=120)


def overview(approach, cells: dict, single_root, out, split, ho, metric, mlabel, x: str = "step",
             logx: bool = True, data: dict | None = None) -> Path:
    """Cohort rows x compression columns: the metric on the fitted slices (held-out with a hold-out). data: a cache
    {(cohort, C): (fine-tuning results, references)} shared by the metrics and variants."""
    s = SETS[1] if ho != "none" else SETS[0]
    col = column(metric, s)
    data = {} if data is None else data
    fig, axes = plt.subplots(len(COHORTS), len(COMPRESSIONS), figsize=(14, 11), squeeze=False)
    for i, cohort in enumerate(COHORTS):
        for j, C in enumerate(COMPRESSIONS):
            ax = axes[i, j]
            ax.set_title(f"{cohort} subjects, {C} %", fontsize=10)
            if (cohort, C) not in cells:
                ax.text(0.5, 0.5, "no fine-tuning results", ha="center", va="center", transform=ax.transAxes,
                        color="0.5")
                ax.set_xticks([]); ax.set_yticks([])
                continue
            run, fts = cells[(cohort, C)]
            if (cohort, C) not in data:
                df = load_finetune(fts)
                data[(cohort, C)] = df, references(single_root, C, split, ho, sorted(df["subject"].unique()))
            df, refs = data[(cohort, C)]
            draw(ax, df, col, outer_steps(run), refs, legend=True, x=x, logx=logx)
            ax.set_ylabel(f"{mlabel}, {s[1]}")
            ax.set_xlabel(XAXES[x][1] + ("" if logx else ", linear axis"))
    fig.suptitle(f"{APPROACHES.get(approach, approach)} vs single-subject baselines: {mlabel} on the {s[1]}, {split}, "
                 f"hold-out {ho}", fontsize=12)
    fig.tight_layout()
    return save(fig, out / f"{approach}_overview_{metric}_{split}_ho-{ho}{suffix(x, logx)}.png", dpi=110)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--single-root", type=Path, default=COMPRESSION_ROOT,
                    help="Root of the single-subject results (<root>/single_subject/...). Default: %(default)s")
    ap.add_argument("--cohort-root", type=Path, default=COMPRESSION_ROOT,
                    help="Root of the cohort runs (<root>/<approach>/compr_<C>/<run>/). Default: %(default)s")
    ap.add_argument("--approaches", nargs="+", default=list(APPROACHES), help="Default: %(default)s")
    ap.add_argument("--out", type=Path, default=None, help="Default: <cohort-root>/figures/cohort_vs_single")
    ap.add_argument("--finetune", choices=("single", "batched", "all"), default="all",
                    help="Which fine-tuning results: the single-subject-loop runs (finetune_single/), the pipeline's "
                         "batched ones (finetune_<split>_s*_n*_ho-*/) or both merged. Default: %(default)s")
    ap.add_argument("--no-fid", action="store_true",
                    help="Skip FID (the references' and single-loop runs' per-subject FIDs from features_final.pt "
                         "are CPU-heavy): PSNR, SSIM and LPIPS rows only")
    ap.add_argument("--x", nargs="+", choices=tuple(XAXES), default=list(XAXES),
                    help="x-axes, one figure set each: the fine-tuning step and / or the fine-tuning time (log_eval.csv "
                         "train_seconds, optimisation only; file names *_time.png). Default: %(default)s")
    ap.add_argument("--xscale", nargs="+", choices=("log", "linear"), default=["log", "linear"],
                    help="x scales, one figure set each: symmetric-log and / or linear (file names *_linx.png). "
                         "Default: %(default)s")
    ap.add_argument("--runs", nargs="+", type=Path, default=None,
                    help="Only these cohort runs (<root>/<approach>/compr_<C>/<run>; root and approach are taken from "
                         "the path, --cohort-root / --approaches are ignored): their figures, and the overviews of "
                         "their protocols over all runs of the approach. Used by the fine-tuning jobs "
                         "(implicit_baselines/slurm/common.sh cohort_figures)")
    ap.add_argument("--no-overview", action="store_true", help="Skip the overview grids")
    a = ap.parse_args(argv)
    global METRICS, WITH_FID, SINGLE_ROOT
    SINGLE_ROOT = a.single_root.expanduser()
    if a.no_fid:
        WITH_FID = False
        METRICS = tuple(m for m in METRICS if m[0] != "fid")
    variants = [(x, sc == "log") for x in a.x for sc in a.xscale]
    if a.runs:                                     # {(root, approach): {run dirs}}
        groups = {}
        for r in a.runs:
            r = r.expanduser().absolute()
            groups.setdefault((r.parents[2], r.parents[1].name), set()).add(r)
    else:
        groups = {(a.cohort_root.expanduser(), approach): None for approach in a.approaches}
    for (root, approach), only in groups.items():
        out = (a.out or root / "figures" / "cohort_vs_single").expanduser()
        by_protocol, wanted, n_runs = {}, set(), 0
        for C, cohort, run in cohort_runs(root, approach):
            n_runs += 1
            mine = only is None or run.absolute() in only
            prots = protocols(run, a.finetune)
            if not prots and mine:
                print(f"{approach}: {run}: no fine-tuning results yet")
            for (split, ho), fts in prots.items():
                if mine:
                    wanted.add((split, ho))
                    for path in plot_protocol(approach, C, cohort, run, split, ho, fts, a.single_root, out, variants):
                        print(f"{approach}: {path}")
                by_protocol.setdefault((split, ho), {}).setdefault((cohort, C), (run, fts))
        for (split, ho), cells in by_protocol.items():
            if a.no_overview or (split, ho) not in wanted:
                continue
            data = {}                              # loaded once, drawn for every metric and variant
            for metric, mlabel in METRICS:
                for x, logx in variants:
                    path = overview(approach, cells, a.single_root, out, split, ho, metric, mlabel, x, logx, data)
                    print(f"{approach}: overview {path}")
        if not n_runs:
            print(f"{approach}: no runs under {root / approach}")


if __name__ == "__main__":
    main()
