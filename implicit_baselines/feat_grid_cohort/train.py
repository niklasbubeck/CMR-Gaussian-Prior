"""
Script 1 of 2: train the cohort feature-grid model (models.py, Neural Volumes-style) -- ONE multi-level dense
feature grid per training subject and ONE MLP shared by all of them that decodes the trilinearly interpolated features
into the intensity -- and save checkpoints along training. finetune_single.py (script 2) fits a
grid per unseen subject through the frozen decoder with the single-subject loop.

Size: --params N (or --param-fraction of a typical training subject's voxels) is the budget of ONE SUBJECT'S GRID:
features x vertices of all levels as close to N as the cell sizes allow, slightly above it at times (models.py). The
shared decoder is not counted (as the Gaussian prior's network); its size is --mlp-width / --mlp-depth.

Data: exactly --n-subjects subjects (default: all) from --start-index of train_subjects.txt of the preprocessed
directory --data-dir (shared/subjects.py; recorded in subjects.json), their SAX ED frames (a 3D grid; --frames ed) and
sampling regions on the GPU (or in RAM: --data-device). Each step takes --subjects-per-batch subjects (an epoch: every
subject once, in random order), draws --points-per-subject region voxels per subject, evaluates the decoder on each
subject's own grid at --psf-samples Monte Carlo samples of each voxel's point-spread function (shared/psf.py), averages
them per voxel and minimises the reconstruction loss (+ --grid-reg x mean f^2). Decoder: Adam (--lr); grids: SparseAdam
(--lr-grid; only the batch's subjects are updated); one --lr-schedule for both over the run's steps.

Length and checkpoints (steps only): --max-steps (2^19 = 524288, also the length of the lr schedule), checkpoints/
step_<step>.pt at --save-steps (default 0 and every power of two up to --max-steps; comparable across cohorts) with the
decoder, the mean training grid and, with --checkpoint-grids (auto: when they take at most 512 MB), every training
grid. last.pt (the full training state, for --resume) at the first epoch end after every --resume-every steps and at
the end.
Every --eval-every steps and at every checkpoint (--eval-at-checkpoints; --volume-eval false: never): a whole-subject
evaluation of the first
--video-subjects training subjects -- all their SAX slices and long-axis views (--la-views, never trained on) rendered
through each plane's PSF with the mean training grid (the population model) and with their learned grids -- PSNR over
the sampling regions, stills for W&B and videos/ (--save-nifti true: also NIfTI).

Logging: CSVs in the run directory and Weights & Biases (group feat_grid_cohort): train/* every epoch (every training
subject once) -- mean and std over the epoch's steps of the loss, batch PSNR, grid feature RMS and decoder gradient
norm -- and volume/* with every whole-volume evaluation.

Output (<out-root>/compr_<c>/<run-name>/, out-root <results>/feat_grid_cohort):
  config.json, subjects.json
  log_train.csv, log_volume.csv, learning_curves.png
  checkpoints/step_<step>.pt     decoder, mean grid (+ the training grids), configuration
  checkpoints/last.pt            full training state: all grids, both optimisers, RNG
  <subject>/videos/, <subject>/predictions/ (--save-nifti): per video subject
  wandb/, DONE

Usage: python feat_grid_cohort/train.py [--n-subjects 100] [--data-dir DIR] [--run-name NAME] [--resume] [--params 10240]
         [--max-steps 524288 --save-steps 0,1,2,4,...] [--grid-features 2] [--mlp-width 64] [--wandb online] ...
"""
import argparse
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))       # repository root: implicit_baselines.shared
sys.path.insert(0, str(Path(__file__).resolve().parent))
from implicit_baselines.shared import coords, curves, files, psf as psf_lib, run, runtime, sizing, subjects, volume  # noqa
from cardiac_eval import hardware  # noqa: E402
from implicit_baselines.shared.sampler import VoxelSampler  # noqa: E402
from implicit_baselines.shared.sax import SaxSet, parse_la_views  # noqa: E402
from implicit_baselines.shared.wandb_utils import WandbLogger, add_wandb_args  # noqa: E402

import common  # noqa: E402
import models  # noqa: E402

PATH_ARGS = ("data_dir", "out_root")
CHECKPOINT_GRIDS_AUTO_BYTES = 512 * 2 ** 20
MAX_STEPS = 2 ** 19                                       # 524288 steps for every cohort (since 2026-11-19; was 256000)


def power_of_two_steps(max_steps: int) -> list[int]:
    """0, 1, 2, 4, ... up to max_steps (and max_steps itself)."""
    out, s = [0], 1
    while s < max_steps:
        out.append(s)
        s *= 2
    return out + [max_steps] if max_steps > 0 else []


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    run.add_path_args(ap, common.DEFAULT_OUT_ROOT)
    subjects.add_data_args(ap)
    psf_lib.add_psf_args(ap)
    models.add_model_args(ap)
    sizing.add_size_args(ap.add_argument_group("grid size (one subject's grid; the shared decoder is not counted)"))

    g = ap.add_argument_group("optimisation")
    g.add_argument("--subjects-per-batch", type=int, default=4,
                   help="Subjects per optimisation step (capped at the training subjects). Default: %(default)s")
    g.add_argument("--points-per-subject", type=int, default=8192,
                   help="Random region voxels per subject per step; the decoder runs at points x --psf-samples "
                        "points. Default: %(default)s")
    g.add_argument("--lr", type=float, default=3e-4, help="Decoder learning rate (Adam). Default: %(default)s")
    g.add_argument("--lr-grid", type=float, default=3e-2,
                   help="Grid learning rate (SparseAdam). Default: %(default)s")
    runtime.add_schedule_args(g, schedule="exponential", warmup=0)            # as metalearn
    g.add_argument("--max-steps", type=int, default=MAX_STEPS,
                   help="Optimisation steps (also the length of the lr schedule). Default: %(default)s (2^19)")
    g.add_argument("--grid-reg", type=float, default=1e-3,
                   help="Weight of the L2 prior on the grid features: grid_reg x mean f^2 (0: none). Default: %(default)s")
    g.add_argument("--loss", choices=["mse", "l1"], default="mse", help="Default: %(default)s")
    g.add_argument("--clip-grad", type=float, default=0.0,
                   help="Clip the decoder gradient norm (0: off; the norm is logged either way). Default: %(default)s")

    g = ap.add_argument_group("checkpoints")
    g.add_argument("--save-steps", type=runtime.int_list, default=None,
                   help="Comma-separated steps at which the decoder and grids are saved as checkpoints/step_<step>.pt "
                        "(exactly there, also within an epoch). Default: 0 and every power of two up to --max-steps")
    g.add_argument("--resume-every", type=int, default=2000,
                   help="Write checkpoints/last.pt (full state for --resume) at the first epoch end after every n "
                        "steps (and at the end). Default: %(default)s")
    g.add_argument("--checkpoint-grids", choices=("auto", "all", "none"), default="auto",
                   help="Store every training grid in the checkpoints (the decoder and the mean grid always are); "
                        f"auto: when they take at most {CHECKPOINT_GRIDS_AUTO_BYTES // 2 ** 20} MB. Default: %(default)s")

    g = ap.add_argument_group("logging and evaluation")
    g.add_argument("--eval-every", type=int, default=10000,
                   help="Whole-volume evaluation of the --video-subjects every n steps (and at step 0). The training "
                        "metrics are logged every epoch regardless. Default: %(default)s")
    volume.add_video_args(g, "Training subjects of the whole-subject evaluation (the first ones, fixed for the run).")
    g.add_argument("--eval-at-checkpoints", type=runtime.str2bool, default=True, metavar="BOOL",
                   help="Also run the whole-subject evaluation at every --save-steps checkpoint (videos/step<s>*). "
                        "Default: %(default)s")
    add_wandb_args(g)

    common.add_runtime_args(ap)
    return ap


def plan_size(args) -> dict:
    """The grid configuration and sizing record (before the run folder exists, which it names): the box from the
    training cohort's geometry, the grid closest to the per-subject budget (the shared decoder not counted)."""
    return models.plan(args, subjects.train_block(args)["subjects"], count_decoder=False)


describe_size = models.describe_size


def evaluate_volumes(decoder, grids, sax: SaxSet, video_subj: list[int], render_kw: dict, args, epoch: int,
                     run_dir: Path, step: int, tag: str) -> tuple[list[dict], dict]:
    """Whole-subject evaluation of fixed training subjects (SaxSet indices video_subj): the decoder on the mean
    training grid and on the subjects' learned grids renders every SAX slice and long-axis view (no fitting). Returns
    per-subject PSNR rows and {subject: output files}."""
    was_training = decoder.training
    decoder.eval()
    W = grids.weight.detach()
    mean = W.mean(0, keepdim=True)
    renders = [("mean grid", common.renderer(decoder, lambda si: mean, sax, **render_kw)),
               ("learned grid", common.renderer(decoder, lambda si: W[si:si + 1], sax, **render_kw))]
    rows, outputs = [], {}
    for si in video_subj:
        sid = sax.subjects[si]
        r = volume.evaluate_subject(sax, si, renders, render_kw["device"],
                                    run_dir / sid / "videos" / tag, fps=args.video_fps,
                                    scale=args.video_scale,
                                    nifti_dir=run_dir / sid / "predictions" if args.save_nifti else None)
        row = dict(epoch=epoch, step=step, subject=sid)
        for label, key in (("mean grid", "mean_grid"), ("learned grid", "learned_grid")):
            row[f"psnr_{key}"] = r["psnr"][label]
            if r["psnr_la"]:
                row[f"psnr_la_{key}"] = r["psnr_la"][label]
        rows.append(row)
        outputs[sid] = r["files"]
    decoder.train(was_training)
    return rows, outputs


def main():
    args, explicit = run.parse_args(build_parser())
    found = run.find_run(args.out_root, args.run_name) if args.resume else None
    size = None if found else plan_size(args)             # the grid size; names the folder compr_<c>
    run_dir, ckpt_dir, resume, stored = run.start(
        args, explicit, PATH_ARGS, found or run.new_run_dir(args.out_root, size, args.run_name, args.name_suffix))
    if args.max_steps < 1:
        raise SystemExit("--max-steps must be positive")
    if stored and "size" in stored:                       # resumed: the run's grid and its sizing record
        size = stored["size"]
    elif size is None:                                    # an existing folder without last.pt, started afresh
        size = plan_size(args)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    amp_dtype, use_scaler, precision = runtime.setup_precision(
        args.precision, models.GridConfig.from_dict(size["grid"]).mlp_activation)   # sine: fp32 under auto

    selection = subjects.run_selection(args, run_dir, resume is not None)
    ids = selection["train"]["subjects"]
    video_subj = list(range(min(args.video_subjects, len(ids)))) if args.volume_eval else []
    sax = SaxSet(args.data_dir, ids, args.frames, args.data_device, args.workers,
                 la_views=parse_la_views(args.la_views), la_subjects=video_subj)
    print(f"run {run_dir}; precision {precision}\ntrain: {sax.summary()}")
    norm = coords.CoordNorm(sax.radius_mm)
    psf = psf_lib.from_args(args)
    print(f"coordinates: {norm.describe()}; {psf.describe()}\n{describe_size(size)}")

    cfg = models.GridConfig.from_dict(size["grid"])
    decoder = models.GridDecoder(cfg).to(device)
    grids = models.make_grids(len(sax), cfg).to(device)
    torch.manual_seed(args.seed)
    B = min(args.subjects_per_batch, len(sax)) if args.subjects_per_batch > 0 else len(sax)
    steps_per_epoch = math.ceil(len(sax) / B)
    total_steps = args.max_steps
    # default (None, kept so in config.json): recomputed from --max-steps, also when a resume extends the run
    save_steps = sorted(set(args.save_steps if args.save_steps is not None else power_of_two_steps(total_steps)))
    opts = [torch.optim.Adam(decoder.parameters(), lr=args.lr), torch.optim.SparseAdam(grids.parameters(), lr=args.lr_grid)]
    f = runtime.lr_factor(args, total_steps)
    scheds = [torch.optim.lr_scheduler.LambdaLR(o, f) for o in opts]
    scaler = torch.amp.GradScaler(device.type, enabled=use_scaler)
    grid_bytes = grids.weight.numel() * grids.weight.element_size()
    keep_grids = args.checkpoint_grids == "all" or (args.checkpoint_grids == "auto"
                                                    and grid_bytes <= CHECKPOINT_GRIDS_AUTO_BYTES)
    n_params = dict(decoder=sum(p.numel() for p in decoder.parameters()), grid_per_subject=cfg.grid_params,
                    grids=grids.weight.numel())
    config = dict(vars(args), baseline=common.BASELINE, precision_resolved=precision, coord_norm=norm.to_dict(),
                  psf=psf_lib.to_dict(psf), size=size, model=asdict(cfg), data_prep=sax.prep["prep"],
                  data_bytes=sax.nbytes, n_params=n_params, n_train=len(sax), steps_per_epoch=steps_per_epoch,
                  checkpoint_steps=save_steps, total_steps=total_steps,
                  checkpoint_grids_resolved=keep_grids)
    config["hardware"] = hardware.record(device)
    files.write_json(config, run_dir / "config.json")
    if resume is None:                                    # a fresh start: a new hardware record
        (run_dir / hardware.FILE).unlink(missing_ok=True)
    hardware.add_segment(run_dir, device, start_step=resume["step"] if resume else 0)
    print(f"{models.describe(cfg, sax.radius_mm)}; grids {grid_bytes / 2 ** 20:.0f} MB ({len(sax)} subjects); "
          f"{steps_per_epoch} steps per epoch, {total_steps} in all ({B} subjects x {args.points_per_subject} voxels x "
          f"{psf.k} PSF samples); checkpoint steps {', '.join(map(str, save_steps))} "
          f"({'with' if keep_grids else 'without'} the training grids)\noptimisers: decoder Adam (lr {args.lr:g}), "
            f"grids SparseAdam (lr {args.lr_grid:g}); {args.lr_schedule} schedule over {total_steps} steps; L2 prior "
            f"{args.grid_reg:g} x mean f^2")

    epoch, step, train_seconds = 0, 0, 0.0
    if resume is not None:
        decoder.load_state_dict(resume["model"])
        grids.weight.data.copy_(resume["grids"].to(device))
        for o, st in zip(opts, resume["optimizers"]):
            o.load_state_dict(st)
        for s, st in zip(scheds, resume["schedulers"]):
            s.load_state_dict(st)
        scaler.load_state_dict(resume["scaler"])
        epoch, step, train_seconds = resume["epoch"], resume["step"], resume["train_seconds"]
        torch.set_rng_state(resume["rng"]["torch"])
    sampler = VoxelSampler(sax, B, args.points_per_subject, psf=psf, norm=norm, device=device, seed=args.seed,
                           epoch_order=True, start_step=step)
    wb = WandbLogger(args, run_dir, config, resume.get("wandb_id") if resume else None, baseline=common.BASELINE,
                     job_type="train")
    logs = {k: files.CSVLog(run_dir / f"log_{k}.csv") for k in ("train", "volume")}
    render_kw = dict(psf=psf, norm=norm, device=device, amp_dtype=amp_dtype, chunk=args.render_points)
    if video_subj:
        print(f"whole-subject evaluation every {args.eval_every} steps: "
              f"{', '.join(sax.subjects[b] for b in video_subj)} (train)")

    def state(full: bool) -> dict:
        d = dict(epoch=epoch, step=step, train_seconds=train_seconds, baseline=common.BASELINE, model_config=asdict(cfg),
                 coords=norm.to_dict(), psf=psf_lib.to_dict(psf), frames=args.frames,
                 model={k: v.detach().cpu() for k, v in decoder.state_dict().items()},
                 mean_grid=grids.weight.detach().mean(0).cpu(), subjects=sax.subjects)
        if full or keep_grids:
            d["grids"] = grids.weight.detach().cpu()
        if full:
            d.update(optimizers=[o.state_dict() for o in opts], schedulers=[s.state_dict() for s in scheds],
                     scaler=scaler.state_dict(), wandb_id=wb.id, rng=dict(torch=torch.get_rng_state()))
        return d

    def volume_evaluation(tag: str) -> None:
        """The whole-subject evaluation of the video subjects (mean grid, learned grids) -> log_volume.csv, W&B,
        <subject>/videos/<tag>*.png."""
        t = time.perf_counter()
        rows, outputs = evaluate_volumes(decoder, grids, sax, video_subj, render_kw, args, epoch, run_dir, step, tag)
        logs["volume"].write(rows)
        log = {"epoch": epoch, "step": step}
        for r in rows:
            log.update({f"volume/{r['subject']}/{k}": v for k, v in r.items() if k.startswith("psnr")})
            log.update(wb.media(outputs[r["subject"]], r["subject"],
                                f"step {step} (epoch {epoch}): ground truth | mean grid | learned grid"))
        wb.log(log)
        print(f"  volume step {step} ({time.perf_counter() - t:.1f} s): " + ", ".join(
            f"{r['subject']} mean / learned grid: SAX {r['psnr_mean_grid']:.2f} / {r['psnr_learned_grid']:.2f} dB"
            + (f", LA {r['psnr_la_mean_grid']:.2f} / {r['psnr_la_learned_grid']:.2f} dB"
               if "psnr_la_mean_grid" in r else "") for r in rows), flush=True)

    def at_step():
        """Checkpoint (--save-steps) and whole-volume evaluation (every --eval-every steps; at the checkpoints with
        --eval-at-checkpoints), as due at the current step."""
        checkpoint = step in save_steps
        if checkpoint:
            files.atomic_save(state(full=False), ckpt_dir / f"step_{step:07d}.pt")
            print(f"  checkpoint step {step} (epoch {epoch})", flush=True)
        if video_subj and (step % args.eval_every == 0 or (checkpoint and args.eval_at_checkpoints)):
            volume_evaluation(f"step{step:07d}")
        if checkpoint or step % args.eval_every == 0:
            curves.plot_run(run_dir, f"{common.BASELINE} {run_dir.parent.name}/{run_dir.name}")

    if resume is None:
        at_step()                                         # step 0: init checkpoint and the untrained evaluation

    def log_epoch(batch_stats: list[torch.Tensor], seconds: float):
        """Mean and std over the epoch's steps of the per-step metrics -> log_train.csv and W&B (train/*)."""
        s = torch.stack(batch_stats).double()             # (steps, 4): loss, mse, feature RMS, decoder gradient norm
        per_batch = dict(loss=s[:, 0], psnr=-10 * torch.log10(s[:, 1].clamp_min(1e-12)), grid_rms=s[:, 2],
                         grad_norm=s[:, 3])
        row = dict(epoch=epoch, step=step, train_seconds=train_seconds, lr=opts[0].param_groups[0]["lr"],
                   lr_grid=opts[1].param_groups[0]["lr"])
        for k, v in per_batch.items():
            row[f"{k}_mean"] = float(v.mean())
            row[f"{k}_std"] = float(v.std()) if len(v) > 1 else 0.0
        row.update(steps_per_s=len(batch_stats) / seconds,
                   voxels_per_s=len(batch_stats) * B * args.points_per_subject / seconds)
        if device.type == "cuda":
            row["gpu_mem_gb"] = torch.cuda.max_memory_allocated(device) / 2 ** 30
        logs["train"].write(row)
        wb.log({"epoch": epoch, "step": step,
                **{f"train/{k}": v for k, v in row.items() if k not in ("step", "epoch")}})
        print(f"epoch {epoch:>5d} | step {step:>7d} | {train_seconds:7.0f} s | loss {row['loss_mean']:.3e} "
              f"+- {row['loss_std']:.1e} | batch PSNR {row['psnr_mean']:6.2f} +- {row['psnr_std']:.2f} dB | "
              f"grid rms {row['grid_rms_mean']:.3g} | grad norm {row['grad_norm_mean']:.3g} | "
              f"{row['steps_per_s']:5.1f} steps/s", flush=True)

    fwd = runtime.maybe_compile(decoder, args.compile, device)
    decoder.train()
    t0 = time.perf_counter()
    last_resume = step
    while step < total_steps:
        batch_stats = []                                  # per step (loss, mse, rms, grad norm), kept on the GPU
        for _ in range(steps_per_epoch):
            batch_stats.append(common.optimisation_step(fwd, decoder, grids, sampler.next(), opts, scaler, scheds,
                                                        args.loss, args.grid_reg, amp_dtype, device, psf.k,
                                                        args.clip_grad))
            step += 1
            at_step()                                     # exactly at the step, also within an epoch
            if step >= total_steps:
                break
        epoch += 1
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds = time.perf_counter() - t0
        train_seconds += seconds
        log_epoch(batch_stats, seconds)
        if step - last_resume >= args.resume_every or step >= total_steps:
            files.atomic_save(state(full=True), ckpt_dir / "last.pt")
            last_resume = step
        t0 = time.perf_counter()
    curves.plot_run(run_dir, f"{common.BASELINE} {run_dir.parent.name}/{run_dir.name}")
    sampler.close()
    (run_dir / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    wb.finish()
    print(f"done: {epoch} epochs, {step} steps, {train_seconds:.0f} s of training; checkpoints in {ckpt_dir}")


if __name__ == "__main__":
    main()
