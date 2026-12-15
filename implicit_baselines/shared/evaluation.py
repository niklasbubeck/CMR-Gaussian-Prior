"""
Evaluation of fitted subjects, shared by the fine-tuning script (metalearn/finetune.py: per-subject weights), metalearn's validation during meta-training and the per-subject baselines
(shared/per_subject.py). The Evaluator, the metrics, hold-out protocols and images are the repository's shared ones
(cardiac_eval/evaluation.py and the rest of cardiac_eval/, README there; re-exported here under the old names); this
module adds the bookkeeping of a fine-tuning run.

  held_out            the hold-out protocol (cardiac_eval.holdout.Holdout: none, every<K> -- every2 is the
                      protocol --, stride<K>, keep<N>; held_out(K) is the legacy every<K> predicate on a slice index)
  Evaluator           PSNR / SSIM / LPIPS / FID / KID of a SaxSet's subjects. It renders through a callback
                      render(plane, frames) -> (F, X, Y) (shared/render.py), so the same metric code serves every model
  make_extractors     the FID / KID feature extractors of --fid-extractors (torch-fidelity / torch-fidelity-med)
  save_fitted         a fine-tuning run's whole-subject outputs at the last step of a checkpoint: stills (ED-only) or
                      videos (cine) of every subject (--video-subjects, default all), NIfTI renderings of all of them
                      (--save-nifti, default on)
  finetune_wandb, log_checkpoint
                      a fine-tuning run's W&B run (in its training run's group) and what it logs per checkpoint
  subject_dir, write_subject_metrics
                      a fine-tuning run's per-subject folders <out>/<subject>/epoch_<e>/ (fitted code / weights, videos,
                      predictions, previews, the subject's metrics); <out>/epoch_<e>/ keeps the aggregate metrics
  add_finetune_args, add_eval_args, select_checkpoints, collect, report, process_checkpoints
                      the bookkeeping of a fine-tuning run: arguments, checkpoint selection, the metric files and grids
                      (<out>/metrics.csv, <metric>_grid.csv), the --watch / --eval-only loop

Metrics (cardiac_eval.metrics; [0, 1] intensities). Renderings are black outside the sampling region and the ground
truth is blacked out the same way. PSNR counts region pixels only; SSIM, LPIPS, FID and KID score whole images, the
black background included (identically black in both):
  psnr, ssim, lpips            rendering vs the fitted slices (every eval_frame_stride-th loaded frame): PSNR pooled over
                               a subject's slices and frames, SSIM / LPIPS the mean over its images; per subject, then
                               averaged over subjects
  *_holdout                    the held-out slices (--holdout: every2, stride<K>, keep<N>, ...), never fitted
  *_holdout_linear             the linear-interpolation reference of the held-out slices (the nearest kept neighbours;
                               model-independent: what a method has to beat between the slices)
  psnr_la, ssim_la, lpips_la   the long-axis views loaded with the subjects (never fitted: interpolation across the SAX
                               slices with ground truth), rendered through the LA PSF; also per view (psnr_la_2ch, ...)
  fid[_<extractor>]_<set>, kid[_<extractor>]_<set>
                               features of rendered images vs real acquired images of the same subjects (every
                               fid_frame_stride-th frame), per extractor (--fid-extractors; the default Inception
                               without a tag). Against the real SAX slices: recon = the fitted slices, holdout = the
                               held-out ones, holdout_linear = their linear reference, interp = the planes halfway
                               between adjacent slices (no ground truth, so only distribution metrics apply). Against
                               the real long-axis views: la = the loaded LA views together. 3D extractors (med3dnet-*):
                               volume = the rendered SAX stack against the real stacks
"""
import time
from pathlib import Path

import pandas as pd
import torch

from cardiac_eval import curves, holdout as holdout_lib, metrics as ce, subjects, volume  # noqa: F401
from cardiac_eval.evaluation import (FEATURE_SETS, GRID_METRICS, METRICS, PRINTED, Evaluator,  # noqa: F401
                                     add_eval_args, feature_distances, held_out, make_extractors)
from cardiac_eval.files import checkpoints

from .wandb_utils import WandbLogger, add_wandb_args

# --------------------------------------------------------------------------------------------- fine-tuning arguments

def add_finetune_args(ap, train_script: str, fitted: str) -> None:
    """The run and data groups of a fine-tuning script (train_script: the training script's name, fitted: what is
    fitted per subject, for the help texts)."""
    g = ap.add_argument_group("run")
    g.add_argument("--train-run", type=Path, required=True, help=f"Run directory of {train_script}")
    g.add_argument("--name", default=None,
                   help="Output folder in the training run. Default: finetune_<split>_s<start-index>_n<n-subjects>"
                        "_ho-<holdout> (--holdout in its canonical spelling: ho-none, ho-every2, ho-stride3, ...)")
    g.add_argument("--ckpts", default="all",
                   help="Training checkpoints: all, last, or comma-separated epochs. Default: %(default)s")
    g.add_argument("--ckpt-stride", type=int, default=1, help="Every n-th of the selected checkpoints. "
                                                              "Default: %(default)s")
    g.add_argument("--watch", action="store_true",
                   help="Keep polling for new checkpoints until the training run is DONE")
    g.add_argument("--poll-seconds", type=float, default=60.0, help="Default: %(default)s")
    g.add_argument("--eval-only", action="store_true",
                   help=f"Re-evaluate the saved {fitted} of the selected checkpoints instead of fitting")
    g = ap.add_argument_group("data (the frames and coordinates are the training run's)")
    subjects.add_finetune_subject_args(g)
    g.add_argument("--data-dir", type=Path, default=None,
                   help="Preprocessed directory. Default: the training run's (its preprocessing must match)")
    subjects.add_device_arg(g)
    holdout_lib.add_holdout_args(g)
    g.add_argument("--la-views", default="2ch,3ch,4ch",
                   help="Long-axis views loaded for evaluation (psnr_la / ssim_la, LA videos and NIfTI): any of 2ch, "
                        "3ch, 4ch, or none. Default: %(default)s")
    g = ap.add_argument_group("whole-subject outputs (at the last fitting step of each checkpoint)")
    volume.add_video_args(g, "Subjects (the first N; -1 = all) whose SAX, LA and in-between-plane stills (ED-only) or "
                             "videos (cine) are saved and logged to W&B.", save_nifti=True, volume_eval=False,
                          render_points=False, video_subjects=-1)
    g = ap.add_argument_group("Weights & Biases (one run per fine-tuning run, in the training run's group)")
    add_wandb_args(g)


@torch.no_grad()
def subject_dir(out: Path, sid: str, k: int) -> Path:
    """A fine-tuning run's folder of subject sid at training checkpoint k: <out>/<subject>/epoch_<k>."""
    return Path(out) / sid / f"epoch_{k:05d}"


def write_subject_metrics(out: Path, k: int, subj_rows: list[dict]) -> None:
    """Each subject's metric rows of checkpoint k -> <out>/<subject>/epoch_<k>/metrics.csv."""
    if not subj_rows:
        return
    for sid, g in pd.DataFrame(subj_rows).groupby("subject"):
        d = subject_dir(out, str(sid), k)
        d.mkdir(parents=True, exist_ok=True)
        g.to_csv(d / "metrics.csv", index=False)


def save_fitted(sax, render, label: str, device, out: Path, k: int, step: int, args) -> None:
    """Whole-subject outputs of fitted subjects (a fine-tuning run, at the last step of checkpoint k): every subject's
    SAX slices, long-axis views and planes halfway between the SAX slices rendered at all loaded frames -- stills
    (ED-only) or videos (cine) (<out>/<subject>/epoch_<k>/videos/) of the --video-subjects subjects (default all),
    NIfTI renderings (.../predictions/) of all of them with --save-nifti."""
    hold = holdout_lib.Holdout(getattr(args, "holdout_every", 0))
    for si, sid in enumerate(sax.subjects):
        video = args.video_subjects < 0 or si < args.video_subjects
        if not (video or args.save_nifti):
            continue
        d = subject_dir(out, sid, k)
        volume.evaluate_subject(sax, si, [(label, render)], device, d / "videos" / f"step{step:06d}",
                                fps=args.video_fps, scale=args.video_scale, video=video,
                                nifti_dir=d / "predictions" if args.save_nifti else None,
                                held=hold.held(sax.n_slices(si)), title=f"{sid}, epoch {k}, fitting step {step}")


WANDB_ID = "wandb_id.txt"


def finetune_wandb(args, run: Path, out: Path, baseline: str, config: dict) -> WandbLogger:
    """The W&B run of a fine-tuning run out (= <run>/<name>) of training run `run`: in the training run's group
    (<baseline>/<compr_c>/<run folder>), named <compr_c>/<run folder>/<name>, tagged finetune, the split, the folder
    name and "images" (with stills / videos); its files in <out>/wandb/, its id in <out>/wandb_id.txt (a rerun / --watch
    continues the same W&B run)."""
    id_file = Path(out) / WANDB_ID
    run_id = id_file.read_text().strip() if id_file.exists() else None
    wb = WandbLogger(args, run, config, run_id, "epoch", baseline=baseline, job_type="finetune",
                     name=f"{Path(run).parent.name}/{Path(run).name}/{Path(out).name}",
                     tags=(args.split, Path(out).name, *(["images"] if args.video_subjects != 0 else [])),
                     wandb_dir=out)
    if wb.id:
        id_file.write_text(wb.id)
    return wb


def _media_files(d: Path, step: int) -> dict:
    """The stills / videos save_fitted wrote to d (a subject's epoch folder) at step: {still[_la, _interp]: path,
    video[...]: path}."""
    out = {}
    for suffix in ("", "_la", "_interp"):
        for p in sorted((d / "videos").glob(f"step{step:06d}{suffix}.*")):
            kind = "still" if p.suffix == ".png" else "video"
            out[kind + suffix] = p
    return out


def log_checkpoint(wb: WandbLogger, out: Path, k: int, ids: list[str]) -> None:
    """W&B entries of checkpoint k of a fine-tuning run, at its last fitting step, against the training epoch:
    eval/<metric> (the run's metrics.csv row: mean over the subjects, FID / KID pooled, fitting statistics),
    eval/<metric>_std (std over the subjects), eval/fit_step, every subject's stills / videos (image/<subject>,
    image_la/..., image_interp/...) and the fine-tuning curves (curves/finetune)."""
    if wb.run is None:
        return
    tdir = Path(out) / f"epoch_{k:05d}"
    if not (tdir / "metrics.csv").exists():
        return
    m = pd.read_csv(tdir / "metrics.csv")
    last = m.loc[m["step"].idxmax()]
    step = int(last["step"])
    log = {"epoch": k, "eval/fit_step": step}
    log.update({f"eval/{c}": float(v) for c, v in last.items()
                if c not in ("train_epoch", "step") and pd.api.types.is_number(v) and pd.notna(v)})
    if (tdir / "metrics_subjects.csv").exists():
        s = pd.read_csv(tdir / "metrics_subjects.csv", dtype={"subject": str})
        s = s[s["step"] == step].drop(columns=["train_epoch", "step"], errors="ignore")
        log.update({f"eval/{c}_std": float(v) for c, v in s.std(numeric_only=True).items() if pd.notna(v)})
    for sid in ids:
        files = _media_files(subject_dir(out, sid, k), step)
        if files:
            log.update(wb.media(files, sid, f"epoch {k}, fitting step {step}: ground truth | fitted"))
    if (Path(out) / "learning_curves.png").exists():
        log["curves/finetune"] = wb.image(Path(out) / "learning_curves.png", f"after epoch {k}")
    wb.log(log)


# ------------------------------------------------------------------------------------------ a fine-tuning run's files

def select_checkpoints(ckpts: list[tuple[int, Path]], spec: str, stride: int) -> list[tuple[int, Path]]:
    """--ckpts all / last / comma-separated epochs, then every --ckpt-stride-th."""
    if spec == "last":
        ckpts = ckpts[-1:]
    elif spec != "all":
        want = {int(s) for s in spec.split(",") if s.strip()}
        ckpts = [c for c in ckpts if c[0] in want]
    return ckpts[::max(1, stride)]


def collect(out: Path) -> None:
    """Concatenate the per-checkpoint metric files (epoch_<e>/metrics.csv, metrics_subjects.csv) and write the
    training epoch x fitting step grids <metric>_grid.csv of GRID_METRICS."""
    parts = [pd.read_csv(p) for p in sorted(out.glob("epoch_*/metrics.csv"))]
    if not parts:
        return
    df = pd.concat(parts, ignore_index=True).sort_values(["train_epoch", "step"])
    df.to_csv(out / "metrics.csv", index=False)
    subj = [pd.read_csv(p, dtype={"subject": str}) for p in sorted(out.glob("epoch_*/metrics_subjects.csv"))]
    if subj:
        pd.concat(subj, ignore_index=True).to_csv(out / "metrics_subjects.csv", index=False)
    for m in GRID_METRICS:
        if m in df:
            df.pivot_table(index="train_epoch", columns="step", values=m).to_csv(out / f"{m}_grid.csv")
    curves.plot_finetune(out, f"fine-tuning {out.parent.name}/{out.name}")


def report(k: int, step: int, summary: dict) -> None:
    print(f"epoch {k:5d}  step {step:6d}  " + "  ".join(f"{m} {summary[m]:.4g}" for m in PRINTED if m in summary),
          flush=True)


def process_checkpoints(args, run: Path, out: Path, fit_checkpoint, eval_saved, wb: WandbLogger | None = None,
                        ids: list[str] = ()) -> None:
    """The main loop of a fine-tuning script: the selected checkpoints of the training run (run/checkpoints/
    epoch_<e>.pt; --ckpts, --ckpt-stride) are fitted (fit_checkpoint(epoch, path); those with out/epoch_<e>/DONE are
    skipped, so a rerun continues) or, with --eval-only, re-evaluated (eval_saved(epoch, path)); collect() after each,
    and each fitted checkpoint logged to W&B (wb, finetune_wandb; log_checkpoint over the subjects ids). --watch keeps
    polling (every --poll-seconds) for new checkpoints until the training run's DONE marker appears."""
    while True:
        finished = (run / "DONE").exists()
        selected = select_checkpoints(checkpoints(run / "checkpoints"), args.ckpts, args.ckpt_stride)
        if args.eval_only:
            for k, p in selected:
                eval_saved(k, p)
            collect(out)
            break
        todo = [(k, p) for k, p in selected if not (out / f"epoch_{k:05d}" / "DONE").exists()]
        for k, p in todo:
            fit_checkpoint(k, p)
            collect(out)
            if wb is not None:
                log_checkpoint(wb, out, k, list(ids))
        if not args.watch or finished:
            break
        if not todo:
            time.sleep(args.poll_seconds)
    if wb is not None:
        wb.finish()
    print(f"results: {out}")
