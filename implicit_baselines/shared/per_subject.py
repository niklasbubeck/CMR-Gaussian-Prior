"""
The per-subject fitting loop of the single-subject baselines -- single_subject/ (a SIREN) and the frozen-decoder inference of the cohort pipelines: every subject of a cohort gets its own network, fitted from scratch one subject
after another, checkpointed and evaluated, and the metrics are summarised over the cohort (shared/cohort.py). The
pipeline's train.py supplies a Spec -- its model, optimisers and network size -- and calls main(spec); everything else
(cohort selection and sharding, data, PSF forward model, schedule, checkpoints, evaluation, videos, NIfTI, W&B, resume)
is here, so the two baselines differ in the model only.

Data: the cohort is --start-index / --n-subjects (default: all) of the --split list (default val_subjects.txt) of the
preprocessed directory --data-dir, or --subjects ID ... (shared/subjects.py, recorded in subjects.json). One subject at
a time is loaded: its SAX cine (--frames) and sampling region on the GPU (or in RAM: --data-device). --holdout (none,
every2 as the evaluation protocol, stride<K>, keep<N>, ...; cardiac_eval.holdout) holds SAX slices out of training; they are evaluated
separately, next to their linear-interpolation reference (default none).
Each step draws --points region voxels, evaluates the network at --psf-samples Monte Carlo samples of each voxel's
point-spread function (shared/psf.py), averages them per voxel and takes one optimiser step on the reconstruction loss
(+ the model's regulariser, if any). Every subject starts from the same initial network (--model-seed) and the same
voxel-draw sequence (--seed).

Evaluation steps (per subject; eval_steps): step 0 (the initial network), --first-eval-step x 2^k below --steps
(default 1, 2, 4, ..., 8192 at 10k steps), every --eval-every steps and the last step -- each with a checkpoint
(checkpoints/step_<s>.pt, the network; since 2026-11-19 every evaluation, before: 16 x 2^k only). last.pt (the full
training state, for --resume) every --resume-every steps and at the end.
Evaluation (shared.evaluation.Evaluator with
the repository's shared metrics, cardiac_eval: PSNR over the sampling region, SSIM / LPIPS / FID / KID on whole images
black outside it): psnr / ssim / lpips of the fitted slices, *_holdout of the held-out ones and *_holdout_linear of
their linear-interpolation reference, *_la of the long-axis views (--la-views, never fitted; rendered through the LA
PSF); FID / KID are not computed per subject (a handful of images): the features of the rendered recon / holdout /
interp / la images (--fid-extractors: Inception or torch-fidelity-med's medical extractors) are pooled over the cohort
instead (cohort_summary.csv at the final step, metrics_pooled.csv per checkpoint); and (--volume-eval) the whole subject rendered at all loaded frames: the shared montages (GT |
INR, PSNR burnt in, held-out slices marked; SAX, LA and the planes halfway between slices) of the --video-subjects
subjects (default all) for W&B and videos/, and (--save-nifti, default true) the renderings as NIfTI in predictions/
at the final step (--nifti-steps all: at every evaluation).

Cohort statistics (shared/cohort.py), rewritten after every finished subject and at the end: metrics_subjects.csv,
metrics.csv (per step: mean / std / min / median / max over the subjects), metrics_train.csv, cohort_summary.csv (the
final step: per metric over the subjects, FID / KID pooled over them) and learning_curves.png. When the whole cohort is
finished (--pooled-fid), FID / KID pooled over all subjects at every checkpoint step, recomputed from the saved
checkpoints: metrics_pooled.csv (for runs that finished without it: python -m implicit_baselines.shared.per_subject
pooled RUN_DIR [RUN_DIR ...]).

Logging: CSVs and Weights & Biases (shared/wandb_utils.py; group = the experiment <baseline>/compr_<c>/<run>), against
the step. One W&B run per subject: train/* every --log-every steps (mean / std over those steps of the loss, the batch
PSNR and the gradient norm) and eval/* (without FID / KID: a handful of images per subject; they stay in the subject's
log_eval.csv), image/*, image_la/*, image_interp/* (video/* for cine) with every evaluation. One cohort run (name
<compr_c>/<run>/cohort, tag cohort) once the pooled FID / KID are computed: pooled/* (FID / KID over all subjects per
checkpoint step, metrics_pooled.csv), cohort/<metric>_{mean,std} (PSNR / SSIM over the subjects per evaluation step,
metrics.csv) and the cohort curves; its id in <run>/wandb_cohort_id.txt.

Output (<out-root>/compr_<c>/<run-name>/):
  config.json, subjects.json
  metrics_subjects.csv, metrics.csv, metrics_train.csv, cohort_summary.csv, learning_curves.png   the cohort
  <subject>/   log_train.csv, log_eval.csv, learning_curves.png, checkpoints/step_<step>.pt, checkpoints/last.pt,
               features_final.pt (FID / KID features, final step), videos/, previews/ (--previews), predictions/
               (--save-nifti), DONE
  wandb/, DONE (the whole cohort is finished)
--resume continues the run: finished subjects are skipped, an interrupted one continues from its last.pt (a larger
--steps continues the finished ones too). --shard I N lets N jobs (a SLURM array) share one run folder.
"""
import argparse
import importlib.util
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from cardiac_eval import curves, files, hardware, holdout as holdout_lib, psf as psf_lib, subjects, volume, wandb_log
from cardiac_eval.sax import SaxSet, parse_la_views

from . import cohort, coords, evaluation, recipe, render, run, runtime, sizing
from .sampler import VoxelSampler
from .wandb_utils import WandbLogger, add_wandb_args

PATH_ARGS = ("data_dir", "out_root")


class Spec:
    """What a per-subject baseline supplies (subclass it; see single_subject/train.py).

    The model is an nn.Module with forward(x (N, 4) normalised coordinates) -> (N,) intensities whose state_dict holds
    everything a checkpoint needs; model_config returns a dataclass that rebuilds it."""
    baseline = "single_subject"                   # results folder <results root>/<baseline>, W&B group
    doc = __doc__                                 # the --help text
    precisions = ("auto", "bf16", "fp16", "tf32", "fp32")
    compile_default = "auto"
    steps = recipe.STEPS
    points = recipe.POINTS
    eval_every = recipe.EVAL_EVERY
    lr_schedule = recipe.LR_SCHEDULE
    size_group = "network size (default width)"

    def add_model_args(self, ap) -> None:
        raise NotImplementedError

    def add_optimisation_args(self, g) -> None:
        """The model's optimiser options (learning rates etc.); --points, the schedule, --loss and --clip-grad are
        added by the loop."""

    def warmup_help(self) -> str:
        return f"{100 * recipe.WARMUP_FRACTION:g} %% of --steps"

    def plan_size(self, args, ids: list[str], slices_from_cohort: bool) -> dict:
        """The sizing record (shared/sizing.py style: width_from, param_fraction, params, params_over_voxels, ...) of
        the cohort ids; may set network options in args (as --width)."""
        raise NotImplementedError

    def describe_size(self, size: dict) -> str:
        return sizing.describe(size)

    def resolve_defaults(self, args, size: dict) -> None:
        """Defaults that depend on the size (learning rates); called before the run is configured."""
        if args.warmup_steps is None:
            args.warmup_steps = recipe.warmup_for(args.steps)

    def activation(self, args) -> str:
        """The activation that decides --precision auto (shared/runtime.py)."""
        return getattr(args, "activation", "relu")

    def model_config(self, args, size: dict):
        raise NotImplementedError

    def build_model(self, cfg, device) -> torch.nn.Module:
        raise NotImplementedError

    def config_from_dict(self, d: dict):
        """The model configuration back from a checkpoint's model_config."""
        raise NotImplementedError

    def describe_model(self, model) -> str:
        return f"{sum(p.numel() for p in model.parameters()) / 1e3:.1f} k parameters"

    def build_optimizers(self, model, args, device) -> list:
        raise NotImplementedError

    def describe_optimizers(self, opts: list, args) -> str:
        return ""

    def learning_rates(self, opts: list, args) -> dict:
        return {f"lr{i or ''}": o.param_groups[0]["lr"] for i, o in enumerate(opts)}

    def regulariser(self, model, args):
        """A callable -> scalar loss term added to the reconstruction loss, or None."""
        return None


def build_parser(spec: Spec) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=spec.doc, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    run.add_path_args(ap, run.results_root() / spec.baseline)
    subjects.add_data_args(ap, single=True)
    ap.add_argument_group("data").add_argument(
        "--shard", type=int, nargs=2, default=None, metavar=("I", "N"),
        help="Fit only the subjects at cohort positions p with p %% N == I (one of N jobs sharing the run folder, e.g. "
             "a SLURM array with a fixed --run-name and --resume); the cohort statistics cover every subject finished "
             "by any of them")
    g = ap.add_argument_group("hold-outs")
    holdout_lib.add_holdout_args(g)
    psf_lib.add_psf_args(ap)
    spec.add_model_args(ap)
    sizing.add_size_args(ap.add_argument_group(spec.size_group), cohort_arg=True)
    ap.add_argument_group("initialisation").add_argument(
        "--init-checkpoint", type=Path, default=None, metavar="PT",
        help="Start every subject from the weights of this checkpoint instead of the random --model-seed "
             "initialisation, e.g. a metalearn checkpoints/epoch_<e>.pt (its network theta) or another single-subject "
             "step_<s>.pt: fine-tuning a prior with exactly the single-subject loop. The architecture and the "
             "coordinate scales must match (checked); the checkpoint's 'net.' prefix is dropped")

    g = ap.add_argument_group("optimisation (per subject)")
    g.add_argument("--points", type=int, default=spec.points,
                   help="Random region voxels per step; the network runs at points x --psf-samples points. "
                        "Default: %(default)s")
    spec.add_optimisation_args(g)
    runtime.add_schedule_args(g, schedule=spec.lr_schedule, warmup=None, warmup_help=spec.warmup_help())
    g.add_argument("--loss", choices=["mse", "l1"], default="mse", help="Default: %(default)s")
    g.add_argument("--clip-grad", type=float, default=0.0,
                   help="Clip the gradient norm (0: off; the norm is logged either way). Default: %(default)s")

    g = ap.add_argument_group("steps, evaluations and checkpoints")
    g.add_argument("--steps", type=int, default=spec.steps, help="Optimisation steps per subject. Default: %(default)s")
    g.add_argument("--resume-every", type=int, default=1000,
                   help="Write checkpoints/last.pt (full state for --resume) every n steps. Default: %(default)s")

    g = ap.add_argument_group("logging")
    g.add_argument("--log-every", type=int, default=100,
                   help="Training metrics (mean / std over the steps since the last row) every n steps. "
                        "Default: %(default)s")
    g.add_argument("--eval-every", type=int, default=spec.eval_every,
                   help="Also evaluate (and checkpoint) every n steps (0: none). Default: %(default)s")
    g.add_argument("--first-eval-step", type=int, default=1,
                   help="Evaluate (and checkpoint) at this x 2^k below --steps (default 1: steps 1, 2, 4, ...; 0: "
                        "none), besides step 0, every --eval-every steps and the last step. Default: %(default)s")
    volume.add_video_args(g, "Subjects (the first ones of the cohort) whose stills / videos (SAX and LA) are saved "
                             "and logged to W&B with every evaluation; -1: every subject (ED: a still per evaluation, "
                             "videos only with more than one frame).", save_nifti=True, render_points=False,
                          video_subjects=-1)
    g.add_argument("--nifti-steps", choices=("final", "all"), default="final",
                   help="With --save-nifti: the NIfTI renderings of every subject at the final step only, or at every "
                        "evaluation. Default: %(default)s")
    g.add_argument("--pooled-fid", type=runtime.str2bool, default=True, metavar="BOOL",
                   help="When the whole cohort is finished: FID / KID pooled over all subjects at every checkpoint step, "
                        "recomputed from the checkpoints (metrics_pooled.csv; with fid / kid in --metrics). "
                        "Default: %(default)s")
    add_wandb_args(g)
    evaluation.add_eval_args(ap)
    runtime.add_runtime_args(ap, spec.precisions, compile_default=spec.compile_default,
                             compile_help="torch.compile the network's training step (needs triton; auto: when "
                                          "available).")
    return ap


def plan_size(spec: Spec, args) -> dict:
    """The network size (before the run folder exists, which it names): --param-fraction of a typical subject -- of the
    --size-cohort range of train_subjects.txt (its median slice count), else of the first sizing.DEFAULT_COHORT
    training subjects with 10 slices."""
    train = subjects.read_split(args.data_dir, "train")
    if args.size_cohort:
        ids = subjects.block(train, *args.size_cohort, "--size-cohort", "train")["subjects"]
    else:
        ids = train[:sizing.DEFAULT_COHORT]
    return spec.plan_size(args, ids, slices_from_cohort=bool(args.size_cohort))


def eval_steps(steps: int, first_eval_step: int, eval_every: int) -> list[int]:
    """The evaluation steps, each with a checkpoint: 0, first_eval_step x 2^k below steps (first_eval_step <= 0:
    none), every eval_every steps (0: none) and steps."""
    out, s = {0, steps}, first_eval_step
    while 0 < s < steps:
        out.add(s)
        s *= 2
    if eval_every > 0:
        out.update(range(eval_every, steps + 1, eval_every))
    return sorted(out)


def train_step(fwd, params, batch, opts, scheds, scaler, loss: str, amp_dtype, device, clip_grad: float,
               psf_k: int = 1, reg=None) -> torch.Tensor:
    """One step on a batch (subject index, normalised coordinates (1, n * psf_k, 4), intensities (1, n)): the network at
    every PSF sample, averaged per voxel, reconstruction loss (+ reg()). Returns the detached (loss, mse, gradient
    norm) without synchronising."""
    _, x, y = batch
    with runtime.autocast(device, amp_dtype):
        pred = fwd(x[0])
    pred = psf_lib.observe(pred.float(), psf_k)
    rec = F.l1_loss(pred, y[0]) if loss == "l1" else F.mse_loss(pred, y[0])
    total = rec + reg() if reg is not None else rec
    for o in opts:
        o.zero_grad(set_to_none=True)
    scaler.scale(total).backward()
    for o in opts:                                        # the norm is logged either way; clipped with clip_grad > 0
        scaler.unscale_(o)
    grad_norm = torch.nn.utils.clip_grad_norm_(params, clip_grad if clip_grad > 0 else float("inf"))
    for o in opts:
        scaler.step(o)
    scaler.update()
    for s in scheds:
        s.step()
    with torch.no_grad():
        mse = rec.detach() if loss == "mse" else F.mse_loss(pred, y[0])
        return torch.stack([rec.detach(), mse, grad_norm.float()])


def fit_subject(spec: Spec, args, run_dir: Path, sid: str, position: int, ctx: dict) -> None:
    """Fit, checkpoint and evaluate the network of subject sid (position: its place in the cohort) into
    <run_dir>/<sid>/, continuing from its last.pt if there is one; ctx: the run's shared settings (main)."""
    device, amp_dtype, cfg, psf, norm = ctx["device"], ctx["amp_dtype"], ctx["cfg"], ctx["psf"], ctx["norm"]
    subj_dir = run_dir / sid
    ckpt_dir = subj_dir / "checkpoints"
    resume = files.load_ckpt(ckpt_dir / "last.pt") if (ckpt_dir / "last.pt").exists() else None
    if resume is None:                                    # a fresh start: drop what an interrupted attempt logged
        for f in ("log_train.csv", "log_eval.csv", cohort.FEATURES):
            (subj_dir / f).unlink(missing_ok=True)
    (subj_dir / cohort.DONE).unlink(missing_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if resume is None:                                    # a fresh start: a new hardware record
        (subj_dir / hardware.FILE).unlink(missing_ok=True)
    hardware.add_segment(subj_dir, device, start_step=resume["step"] if resume else 0)
    torch.manual_seed(args.seed)                          # every subject: the same initialisation and draw sequence

    sax = SaxSet(args.data_dir, [sid], args.frames, args.data_device, args.workers,
                 la_views=parse_la_views(args.la_views))
    hold = evaluation.held_out(args.holdout_every)
    held = hold.held(sax.n_slices(0))
    video = args.video_subjects < 0 or position < args.video_subjects
    print(f"\n[{position + 1}/{args.n_subjects}] subject {sid}: {sax.summary()}; held-out slices ({hold.spec}): "
          f"{held}"
          + (f"; resuming at step {resume['step']}" if resume else ""), flush=True)

    model = spec.build_model(cfg, device)
    opts = spec.build_optimizers(model, args, device)
    scheds = [torch.optim.lr_scheduler.LambdaLR(o, runtime.lr_factor(args, args.steps)) for o in opts]
    scaler = torch.amp.GradScaler(device.type, enabled=ctx["use_scaler"])
    reg = spec.regulariser(model, args)
    if position == 0 or resume:
        print(f"{spec.describe_model(model)}; {args.points} voxels x {psf.k} PSF samples per step\n"
              f"{spec.describe_optimizers(opts, args)}")

    step, train_seconds = 0, 0.0
    if resume is None and ctx.get("init_state") is not None:   # --init-checkpoint: the prior's weights at step 0
        model.load_state_dict(ctx["init_state"])
    if resume is not None:
        model.load_state_dict(resume["model"])
        for o, st in zip(opts, resume["optimizer"]):
            o.load_state_dict(st)
        for s, st in zip(scheds, resume["scheduler"]):
            s.load_state_dict(st)
        scaler.load_state_dict(resume["scaler"])
        step, train_seconds = resume["step"], resume["train_seconds"]
        torch.set_rng_state(resume["rng"]["torch"])
    sampler = VoxelSampler(sax, 0, args.points, psf=psf, norm=norm, device=device, seed=args.seed,
                           holdout=hold, start_step=step)
    wb = WandbLogger(args, run_dir, dict(ctx["config"], subject=sid, cohort_position=position),
                     resume.get("wandb_id") if resume else None, step_metric="step", baseline=spec.baseline,
                     mode=wandb_log.subject_mode(args, position),        # W&B only for the first --wandb-subjects
                     job_type="fit", name=f"{run_dir.parent.name}/{run_dir.name}/{sid}",
                     tags=((args.split,) if args.split and not args.subjects else ()) + (("images",) if video else ()))
    logs = {k: files.CSVLog(subj_dir / f"log_{k}.csv") for k in ("train", "eval")}
    ev = evaluation.Evaluator.from_args(sax, args, device, ctx["incep"])
    render_kw = dict(psf=psf, norm=norm, device=device, amp_dtype=amp_dtype, chunk=args.eval_chunk)
    save = set(ctx["save_steps"])                         # the evaluation steps, each with a checkpoint

    def state(full_state: bool) -> dict:
        d = dict(step=step, train_seconds=train_seconds, subject=sid, holdout_every=args.holdout_every,
                 baseline=spec.baseline, model_config=asdict(cfg),
                 model={k: v.detach().cpu() for k, v in model.state_dict().items()},
                 coords=norm.to_dict(), psf=psf_lib.to_dict(psf), frames=args.frames)
        if full_state:
            d.update(optimizer=[o.state_dict() for o in opts], scheduler=[s.state_dict() for s in scheds],
                     scaler=scaler.state_dict(), wandb_id=wb.id, rng=dict(torch=torch.get_rng_state()))
        return d

    def evaluate():
        """The Evaluator's metrics and the whole-volume PSNR / stills / NIfTI at the current step -> log_eval.csv,
        W&B; at the final step also the Inception features for the cohort's pooled FID / KID."""
        t = time.perf_counter()
        final = step == args.steps
        model.eval()
        rend = render.renderer(lambda si: model, sax, **render_kw)
        summary, _ = ev(rend, distances=False)           # FID / KID only pooled over the cohort (cohort.py)
        if final and ev.extractors:
            files.atomic_save(cohort.feature_record(ev), subj_dir / cohort.FEATURES)
        if args.previews:
            ev.preview(rend, subj_dir / "previews" / f"step{step:07d}.png")
        row = dict(step=step, train_seconds=train_seconds, **summary)
        log = {"step": step}
        nifti = args.save_nifti and (final or args.nifti_steps == "all")
        if args.volume_eval and (video or nifti):         # stills / videos / NIfTI (its PSNR repeats psnr, psnr_la)
            r = volume.evaluate_subject(sax, 0, [("INR", rend)], device, subj_dir / "videos" / f"step{step:07d}",
                                        fps=args.video_fps, scale=args.video_scale, video=video,
                                        nifti_dir=subj_dir / "predictions" if nifti else None, held=held,
                                        title=f"{sid}, step {step}")
            log.update(wb.media(r["files"], sid, f"step {step}: ground truth | INR"))
        model.train()
        logs["eval"].write(row)
        curves.plot_run(subj_dir, f"{spec.baseline} {sid}: {run_dir.parent.name}/{run_dir.name}")
        wb.log({**log, **{f"eval/{k}": v for k, v in row.items()           # FID / KID: pooled, in the cohort run
                          if k != "step" and not k.startswith(("fid_", "kid_"))}})
        print(f"  eval step {step} ({time.perf_counter() - t:.1f} s): " + "  ".join(
            f"{k} {row[k]:.4g}" for k in evaluation.PRINTED if k in row), flush=True)

    def at_step(checkpoint: bool, eval_due: bool):
        """Checkpoint, evaluation and last.pt, as due at the current step."""
        if checkpoint:
            files.atomic_save(state(full_state=False), ckpt_dir / f"step_{step:07d}.pt")
            print(f"  checkpoint step {step}")
        if checkpoint or eval_due:
            evaluate()
        if step > 0 and (step % args.resume_every == 0 or step == args.steps):
            files.atomic_save(state(full_state=True), ckpt_dir / "last.pt")

    def log_window(stats: list[torch.Tensor], seconds: float):
        """Mean and std over the steps since the last row -> log_train.csv and W&B (train/*)."""
        s = torch.stack(stats).double()                   # (steps, 3): loss, mse, gradient norm
        per_step = dict(loss=s[:, 0], psnr=-10 * torch.log10(s[:, 1].clamp_min(1e-12)), grad_norm=s[:, 2])
        row = dict(step=step, train_seconds=train_seconds, **spec.learning_rates(opts, args))
        for k, v in per_step.items():
            row[f"{k}_mean"] = float(v.mean())
            row[f"{k}_std"] = float(v.std()) if len(v) > 1 else 0.0
        row.update(steps_per_s=len(stats) / seconds, voxels_per_s=len(stats) * args.points / seconds)
        if device.type == "cuda":
            row["gpu_mem_gb"] = torch.cuda.max_memory_allocated(device) / 2 ** 30
        logs["train"].write(row)
        wb.log({"step": step, **{f"train/{k}": v for k, v in row.items() if k != "step"}})
        print(f"step {step:>7d} | {train_seconds:7.0f} s | loss {row['loss_mean']:.3e} +- {row['loss_std']:.1e} | "
              f"batch PSNR {row['psnr_mean']:6.2f} +- {row['psnr_std']:.2f} dB | grad norm "
              f"{row['grad_norm_mean']:.3g} | {row['steps_per_s']:6.1f} steps/s", flush=True)

    if resume is None:
        at_step(checkpoint=True, eval_due=True)           # step 0: init checkpoint and the untrained evaluation

    fwd = runtime.maybe_compile(model, args.compile, device)
    params = list(model.parameters())
    stats, window_seconds = [], 0.0
    t0 = time.perf_counter()
    while step < args.steps:
        stats.append(train_step(fwd, params, sampler.next(), opts, scheds, scaler, args.loss, amp_dtype, device,
                                args.clip_grad, psf.k, reg))
        step += 1
        log_due = step % args.log_every == 0 or step == args.steps
        eval_due = step in save                           # evaluation + checkpoint (eval_steps)
        resume_due = step % args.resume_every == 0
        if log_due or eval_due or resume_due:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            seconds = time.perf_counter() - t0
            train_seconds += seconds
            window_seconds += seconds
            if log_due:
                log_window(stats, window_seconds)
                stats, window_seconds = [], 0.0
            at_step(checkpoint=eval_due, eval_due=eval_due)
            t0 = time.perf_counter()
    sampler.close()
    wb.finish()
    cohort.mark_done(subj_dir, step, train_seconds)
    print(f"subject {sid} done: {step} steps, {train_seconds:.0f} s of training")
    del model, opts, scheds, sampler, sax, ev
    if device.type == "cuda":
        torch.cuda.empty_cache()


def main(spec: Spec, argv=None) -> None:
    args, explicit = run.parse_args(build_parser(spec)) if argv is None else _parse(spec, argv)
    found = run.find_run(args.out_root, args.run_name) if args.resume else None
    size = None if found else plan_size(spec, args)       # the network size; names the folder compr_<c>
    run_dir, _, _, stored = run.start(
        args, explicit, PATH_ARGS, found or run.new_run_dir(args.out_root, size, args.run_name, args.name_suffix),
        ckpt_subdir=None)                                 # checkpoints per subject: <subject>/checkpoints
    save_steps = eval_steps(args.steps, args.first_eval_step, args.eval_every)
    if stored and "size" in stored:                       # resumed: the run's sizing record
        size = stored["size"]
    elif size is None:                                    # an existing folder without config.json, started afresh
        size = plan_size(spec, args)
    spec.resolve_defaults(args, size)
    device = torch.device(args.device)
    amp_dtype, use_scaler, precision = runtime.setup_precision(args.precision, spec.activation(args))

    selection = subjects.run_selection(args, run_dir, stored is not None, single=True)
    ids = selection["train"]["subjects"]
    sel = selection["train"]
    prep = subjects.prep_config(args.data_dir)["prep"]
    norm = coords.CoordNorm(float(prep["crop_radius_mm"]))
    psf = psf_lib.from_args(args)
    cfg = spec.model_config(args, size)
    n_params = sum(p.numel() for p in spec.build_model(cfg, "cpu").parameters())
    init_state, init_info = load_init(args.init_checkpoint, spec, cfg, norm) if args.init_checkpoint else (None, None)
    config = dict({k: v for k, v in vars(args).items() if k != "shard"}, baseline=spec.baseline,
                  precision_resolved=precision, coord_norm=norm.to_dict(), psf=psf_lib.to_dict(psf), size=size,
                  model=asdict(cfg), data_prep=prep, n_params=n_params, checkpoint_steps=save_steps,
                  init=init_info, hardware=hardware.record(device))
    files.write_json(config, run_dir / "config.json")
    which = (f"{sel['split']}_subjects.txt [{sel['start_index']}:{sel['start_index'] + sel['n_subjects']}]"
             if sel["split"] else "--subjects")
    mine = [p for p in range(len(ids)) if args.shard is None or p % args.shard[1] == args.shard[0]]
    print(f"{spec.baseline} run {run_dir}; precision {precision}\ncohort: {len(ids)} subjects ({which}), fitted one "
          f"after another" + (f"; shard {args.shard[0]} of {args.shard[1]}: {len(mine)} of them" if args.shard else "")
          + f"\ncoordinates: {norm.describe()}; {psf.describe()}\n{spec.describe_size(size)}\n"
          f"{args.lr_schedule} schedule, {args.warmup_steps} warm-up steps, {args.steps} steps; evaluation and "
          f"checkpoint steps {', '.join(map(str, save_steps))}")

    want = {m.strip() for m in args.metrics.split(",")}
    if init_info:
        print(f"initialisation: {init_info['path']} (epoch {init_info.get('epoch')}, step {init_info.get('step')})")
    ctx = dict(device=device, amp_dtype=amp_dtype, use_scaler=use_scaler, cfg=cfg, psf=psf, norm=norm,
               save_steps=save_steps, config=config, init_state=init_state,
               incep=evaluation.make_extractors(args, device) or None)
    for i in mine:
        sid = ids[i]
        done = cohort.done_step(run_dir / sid)
        if done is not None and done >= args.steps:
            print(f"[{i + 1}/{len(ids)}] subject {sid}: finished ({done} steps), skipped")
            continue
        fit_subject(spec, args, run_dir, sid, i, ctx)
        print(f"cohort: {cohort.describe(cohort.aggregate(run_dir, ids, args))}", flush=True)
    summary = cohort.aggregate(run_dir, ids, args)
    n_done = sum((cohort.done_step(run_dir / s) or 0) >= args.steps for s in ids)
    if n_done == len(ids):                                # the whole cohort (every shard) is finished
        lock = run_dir / "metrics_pooled.lock"            # held by the one shard computing them
        if (args.pooled_fid and want & {"fid", "kid"} and not cohort.pooled_complete(run_dir, len(ids), args.steps)
                and _claim(lock)):
            try:
                cohort.pooled_checkpoint_metrics(run_dir, ids, args, spec, device, ctx["incep"], args.workers,
                                                 psf=psf, norm=norm)
                summary = cohort.aggregate(run_dir, ids, args)
                log_cohort_wandb(run_dir, args, spec.baseline)
            except Exception as e:                        # noqa: BLE001 (the run itself is finished)
                print(f"pooled FID / KID not computed: {type(e).__name__}: {e} (python -m "
                      f"implicit_baselines.shared.per_subject pooled {run_dir})")
            finally:
                lock.unlink(missing_ok=True)
        (run_dir / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    print(f"\ndone: {len(mine)} subjects x {args.steps} steps; {n_done} of the cohort's {len(ids)} finished\n"
          f"cohort at step {args.steps}: {cohort.describe(summary)}\n"
          f"summary: {run_dir / 'cohort_summary.csv'}; per step: {run_dir / 'metrics.csv'}")


ARCH_KEYS = ("depth", "width", "activation", "omega", "encoding", "n_freqs", "n_freqs_time", "n_features", "sigma",
             "sigma_time", "time_mode", "output_act")


def load_init(path: Path, spec: Spec, cfg, norm) -> tuple[dict, dict]:
    """--init-checkpoint: (the model state dict to start every subject from, a record for config.json). The
    checkpoint's network -- a metalearn epoch_<e>.pt (state dict keys net.params.*) or a per-subject step_<s>.pt --
    must have this run's architecture (ARCH_KEYS of model_config; not the seed) and coordinate scales."""
    ck = files.load_ckpt(Path(path))
    mine, theirs = asdict(cfg), ck.get("model_config", {})
    diff = {k: (mine.get(k), theirs.get(k)) for k in ARCH_KEYS if k in mine and k in theirs and mine[k] != theirs[k]}
    if diff:
        raise SystemExit(f"--init-checkpoint {path}: architecture differs (this run, checkpoint): {diff}")
    if "coords" in ck and ck["coords"] != norm.to_dict():
        raise SystemExit(f"--init-checkpoint {path}: coordinate scales {ck['coords']} != this run's {norm.to_dict()}")
    state = {k.removeprefix("net."): v for k, v in ck["model"].items()}
    expected = set(spec.build_model(cfg, "cpu").state_dict())
    if set(state) != expected:
        raise SystemExit(f"--init-checkpoint {path}: parameters {sorted(state)} != the model's {sorted(expected)}")
    return state, dict(path=str(path), epoch=ck.get("epoch"), step=ck.get("step"), baseline=ck.get("baseline"),
                       psf=ck.get("psf"), frames=ck.get("frames"))


def _claim(path: Path) -> bool:
    """Create path exclusively: True for the one process (of a run's shards) that gets to do the job."""
    try:
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        return True
    except FileExistsError:
        return False


COHORT_WANDB_ID = "wandb_cohort_id.txt"
COHORT_KEYS = ("psnr", "ssim", "lpips", "psnr_holdout", "ssim_holdout", "lpips_holdout", "psnr_holdout_linear",
               "ssim_holdout_linear", "lpips_holdout_linear", "psnr_la", "ssim_la", "lpips_la", "train_seconds")


def log_cohort_wandb(run_dir: Path, args, baseline: str) -> None:
    """The experiment's W&B cohort run (in its group, name <compr_c>/<run>/cohort, tag cohort), against the step:
    pooled/* -- FID / KID pooled over all subjects at every checkpoint step (metrics_pooled.csv) -- and
    cohort/<metric>_mean / _std over the subjects at every evaluation step (metrics.csv; COHORT_KEYS), plus the cohort
    curves (curves/cohort). Its id is kept in <run_dir>/wandb_cohort_id.txt: a later call (the pooled CLI) logs into
    the same run again. Never raises (the run's results are on disk)."""
    import pandas as pd
    run_dir = Path(run_dir)
    pooled = run_dir / cohort.POOLED
    if args.wandb == "disabled" or not pooled.exists():
        return
    try:
        id_file = run_dir / COHORT_WANDB_ID
        run_id = id_file.read_text().strip() if id_file.exists() else None
        wb = WandbLogger(args, run_dir, vars(args), run_id, "step", baseline=baseline, job_type="cohort",
                         name=f"{run_dir.parent.name}/{run_dir.name}/cohort", tags=(args.split,))
        if wb.run is None:
            return
        id_file.write_text(wb.id)
        rows: dict[int, dict] = {}
        for _, r in pd.read_csv(pooled).iterrows():
            rows.setdefault(int(r["step"]), {}).update(
                {f"pooled/{c}": float(v) for c, v in r.items() if c != "step" and pd.notna(v)})
        if (run_dir / "metrics.csv").exists():
            m = pd.read_csv(run_dir / "metrics.csv")
            cols = [c for c in m.columns if c == "n_subjects" or any(c in (f"{k}_mean", f"{k}_std") for k in COHORT_KEYS)]
            for _, r in m.iterrows():
                rows.setdefault(int(r["step"]), {}).update(
                    {f"cohort/{c}": float(r[c]) for c in cols if pd.notna(r[c])})
        for step in sorted(rows):
            wb.log({"step": step, **rows[step]})
        if (run_dir / "learning_curves.png").exists():
            wb.log({"step": max(rows), "curves/cohort": wb.image(run_dir / "learning_curves.png")})
        wb.finish()
        print(f"cohort W&B run: {len(rows)} steps logged (pooled FID / KID, cohort mean / std)")
    except Exception as e:                                # noqa: BLE001 (never fail a finished run over W&B)
        print(f"cohort W&B run not logged: {type(e).__name__}: {e}")


SPECS = {"single_subject": ("single_subject/train.py", "SirenSpec"),
         "feat_grid_cohort_single": ("feat_grid_cohort/finetune_single.py", "GridSpec")}


def load_spec(baseline: str) -> Spec:
    """The Spec of a per-subject baseline, from its script, which imports its own folder's modules by bare name
    (`import models`, `import common`). Several pipelines have a models.py, so a module of that name cached from
    another pipeline's folder is dropped from sys.modules first and the folder put first on sys.path: every spec gets
    its own folder's modules, also when one process loads several (pooled_cli over runs of different baselines).
    Specs loaded before keep the modules they imported (they hold the references)."""
    rel, name = SPECS[baseline]
    path = Path(__file__).resolve().parents[1] / rel
    folder = path.parent
    for f in folder.glob("*.py"):
        cached = sys.modules.get(f.stem)
        if cached is not None and Path(getattr(cached, "__file__", "") or "").resolve().parent != folder:
            del sys.modules[f.stem]
    if str(folder) in sys.path:
        sys.path.remove(str(folder))
    sys.path.insert(0, str(folder))
    s = importlib.util.spec_from_file_location(f"_spec_{baseline}", path)
    mod = importlib.util.module_from_spec(s)
    s.loader.exec_module(mod)
    return getattr(mod, name)()


def pooled_cli(argv=None) -> None:
    """python -m implicit_baselines.shared.per_subject pooled RUN_DIR [RUN_DIR ...] [--metrics fid,kid]
    [--device cuda] [--wandb online|offline|disabled]: metrics_pooled.csv of finished per-subject runs, from their
    checkpoints, and the experiment's W&B cohort run (log_cohort_wandb)."""
    ap = argparse.ArgumentParser(description=pooled_cli.__doc__)
    ap.add_argument("cmd", choices=["pooled"])
    ap.add_argument("run_dirs", nargs="+", type=Path)
    ap.add_argument("--metrics", default=None, help="Default: the run's (fid,kid when it had neither)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--wandb", choices=("online", "offline", "disabled"), default=None,
                    help="The cohort run's W&B mode. Default: the run's")
    a = ap.parse_args(argv)
    for d in a.run_dirs:
        cfg = json.loads((d / "config.json").read_text())
        args = argparse.Namespace(**cfg)
        args.data_dir = Path(args.data_dir)
        if a.metrics:
            args.metrics = a.metrics
        elif not {m.strip() for m in args.metrics.split(",")} & {"fid", "kid"}:
            args.metrics = "fid,kid"
        args.data_device = "cpu" if a.device == "cpu" else args.data_device
        ids = json.loads((d / subjects.MANIFEST).read_text())["train"]["subjects"]
        spec = load_spec(cfg.get("baseline", "single_subject"))
        print(f"{d} ({cfg.get('baseline', 'single_subject')}, {len(ids)} subjects)")
        if cohort.pooled_checkpoint_metrics(d, ids, args, spec, a.device, workers=a.workers) is not None:
            if a.wandb:
                args.wandb = a.wandb
            log_cohort_wandb(d, args, cfg.get("baseline", "single_subject"))


def _parse(spec: Spec, argv: list[str]):
    """run.parse_args for an explicit argument list (tests)."""
    import sys
    old = sys.argv
    sys.argv = [old[0], *argv]
    try:
        return run.parse_args(build_parser(spec))
    finally:
        sys.argv = old


if __name__ == "__main__":
    pooled_cli()
