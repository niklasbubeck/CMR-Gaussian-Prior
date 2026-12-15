"""
Script 1 of 2: meta-learn an initialisation theta of a coordinate MLP f(x, y, z, t) -> intensity for UK Biobank cine
CMR with Reptile (the paradigm is described in reptile.py, the network in models.py) and save checkpoints along
meta-training. finetune.py (script 2) fine-tunes every checkpoint on unseen subjects. Data, run handling,
evaluation, videos and W&B are in the repository's shared/ package.

Data: exactly --n-subjects training subjects (default: all) from --start-index of train_subjects.txt of the
preprocessed directory --data-dir (shared/subjects.py; recorded in subjects.json), their SAX cines (--frames) and
sampling regions held on the GPU (or in RAM: --data-device); optionally --val-n-subjects validation subjects from
--val-start-index of val_subjects.txt, evaluated during meta-training. The network sees fixed physical coordinates (shared/coords.py). An epoch is
one pass over the training subjects in random meta-batches of --subjects-per-batch (ceil(n / --subjects-per-batch)
outer steps); each outer step draws K x --inner-points region voxels per subject (K = --inner-steps), each with
--psf-samples Monte Carlo samples of its point-spread function (shared/psf.py), runs the K inner steps (per-subject
Adam at --inner-lr, by default the recipe's fine-tuning lr) and moves theta towards the adapted weights: the outer
optimiser (--optimizer: Adam by default; sgd = plain Reptile) steps on the pseudo-gradient theta - mean phi_K with --lr.

Checkpoints: at epochs --first-save-epoch x 2^k up to --last-save-epoch (default 2, 4, 8, ..., 1024), plus epoch 0
(the random initialisation, i.e. the baseline without meta-learning; --save-init). --epochs must exceed the last of
them. last.pt (the full training state, for --resume) every --resume-every epochs and at the end.
Every --eval-every epochs (and at epoch 0):
  validation (the --val-n-subjects validation subjects; the --holdout SAX slices held out, default every2:
    cardiac_eval.holdout): theta and the K inner steps from theta on the other slices, PSNR / SSIM over the sampling region of the
    fitted and the held-out slices and of the long-axis views (--la-views, never fitted; shared.evaluation.Evaluator,
    every --val-frame-stride-th frame);
  whole-subject evaluation (--volume-eval) of the first --video-subjects subjects of --video-split: all their SAX
    slices and long-axis views at all loaded frames rendered with theta and after the K inner steps (each plane through
    its own PSF), PSNR over the sampling regions, videos and stills (ground truth | meta-learned init | after K inner
    steps; SAX and LA) for W&B and videos/ (--save-nifti true, default false: also NIfTI).

Logging: CSVs in the run directory and Weights & Biases (--wandb online | offline | disabled): train/* at the end of
every epoch -- mean and std over the epoch's outer steps of the batch PSNR at theta (first inner step) and before
the last inner step, and the pseudo-gradient norm -- and val/*, volume/*, video/* with every evaluation.

Output (<out-root>/<run-name>/):
  config.json, subjects.json
  log_train.csv   per epoch: step, seconds, learning rate, mean / std over the epoch's outer steps of the batch PSNR
                  at theta (psnr_theta) and before the last inner step (psnr_inner_last), pseudo-gradient norm,
                  throughput
  log_val.csv     validation PSNR / SSIM (SAX fitted / held out, LA) at theta (*_init) and after K steps (*_adapted)
  log_volume.csv  whole-subject PSNR (SAX, LA) of the video subjects (meta-learned init, after the K inner steps)
  checkpoints/epoch_<epoch>.pt   theta, model / Reptile / coordinate / PSF settings (finetune.py)
  checkpoints/last.pt            full training state (optimizer, RNG, W&B run id)
  learning_curves.png            training, validation and whole-subject curves, redrawn at every evaluation
  <subject>/videos/epoch<epoch>[_la].png / .mp4 (videos only with more than one frame loaded), <subject>/predictions/ (--save-nifti): per video subject
  wandb/                         W&B run files
  DONE                           written when training finished (finetune.py --watch stops then)

Usage: python metalearn/meta_train.py [--n-subjects 100] [--start-index 0] [--val-start-index 0 --val-n-subjects 16]
         [--data-dir DIR] [--out-root DIR] [--run-name NAME] [--resume] [--epochs 1100] [--depth 5] [--width 256]
         [--activation sine] [--inner-steps 32] [--lr 1e-4] [--psf-samples 16] [--wandb online] ...
"""
import argparse
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))       # repository root: implicit_baselines.shared
from implicit_baselines.shared import coords, curves, evaluation, files, optim, psf as psf_lib, recipe, run, runtime, sizing, subjects, volume  # noqa
from implicit_baselines.shared.sampler import VoxelSampler  # noqa: E402
from cardiac_eval import hardware, holdout as holdout_lib  # noqa: E402
from implicit_baselines.shared.sax import SaxSet, parse_la_views  # noqa: E402
from implicit_baselines.shared.wandb_utils import WandbLogger, add_wandb_args  # noqa: E402

import common  # noqa: E402
import models  # noqa: E402
import reptile  # noqa: E402
import volume_eval  # noqa: E402

PATH_ARGS = ("data_dir", "out_root")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    run.add_path_args(ap, common.DEFAULT_OUT_ROOT)
    subjects.add_data_args(ap, val=True)
    psf_lib.add_psf_args(ap)
    models.add_model_args(ap)
    sizing.add_size_args(ap.add_argument_group("network size (default width)"))
    reptile.add_reptile_args(ap)

    g = ap.add_argument_group("outer optimisation")
    g.add_argument("--subjects-per-batch", type=int, default=4,
                   help="Subjects per outer step (the meta-batch; capped at the training subjects). "
                        "Default: %(default)s")
    g.add_argument("--lr", type=float, default=1e-4,
                   help="Outer (peak) learning rate of theta on the pseudo-gradient theta - mean phi_K (Adam; with "
                        "--optimizer sgd the Reptile step size epsilon, the fraction of the way to the adapted weights; "
                        "with --optimizer muon: of the non-hidden parameters), decayed by --lr-schedule over the run "
                        "(default: exponentially to --lr-min-factor 0.01, 1e-4 -> 1e-6). Default: %(default)s")
    optim.add_optimizer_args(g, sgd=True)
    runtime.add_schedule_args(g, schedule="exponential", warmup=0)
    g.add_argument("--max-steps", type=int, default=0,
                   help="Stop after this many outer steps (also the length of the outer lr schedule); 0: --epochs "
                        "whole epochs. Default: %(default)s")
    g.add_argument("--save-steps", type=runtime.int_list, default=None,
                   help="Comma-separated outer steps at which theta is saved as checkpoints/step_<step>.pt (exactly "
                        "there, also within an epoch: comparable across cohorts of any size), e.g. "
                        "0,250,500,1000,2000,4000,8000,16000; replaces the epoch checkpoints. Default: none (epoch "
                        "checkpoints)")
    g.add_argument("--clip-grad", type=float, default=0.0,
                   help="Clip the outer gradient norm (0: off; the norm is logged either way). Default: %(default)s")

    run.add_epoch_args(ap, "random initialisation; finetune.py's no-meta-learning baseline")

    g = ap.add_argument_group("logging and evaluation")
    g.add_argument("--eval-every", type=int, default=10,
                   help="Validation and whole-volume evaluation every n epochs (and at epoch 0). The training metrics "
                        "are logged every epoch regardless. Default: %(default)s")
    holdout_lib.add_holdout_args(g, default=2, inherit_note="Validation subjects only: their held-out slices are left "
                                                            "out of the inner loop. ")
    g.add_argument("--val-frame-stride", type=int, default=5,
                   help="Validation PSNR / SSIM on every n-th loaded frame. Default: %(default)s")
    volume.add_video_args(g, "Subjects of the whole-subject evaluation (the first of --video-split, fixed for the run).")
    g.add_argument("--video-split", choices=("train", "val"), default="train",
                   help="train: training subjects (inner loop on all their slices); val: validation subjects (inner "
                        "loop without the --holdout slices; the video shows all). Default: %(default)s")
    add_wandb_args(g)

    common.add_runtime_args(ap)
    return ap


def plan_size(args) -> dict:
    """The default width (shared/sizing.py): --param-fraction of a typical subject of the training range, from the
    files (before the run folder exists, which it names)."""
    ids = subjects.train_block(args)["subjects"]
    return sizing.plan(args, ids, models.Encoding(models.model_config(args)).out_dim)


def adapted(meta: reptile.MetaLearner, sax: SaxSet, rows: list[int], holdout, psf, norm, seed: int, amp_dtype,
            device):
    """theta and the K inner steps from theta (fixed seed, the same at every evaluation) for SaxSet subjects `rows`
    on their kept slices (holdout: a cardiac_eval.holdout protocol, per subject by its stack size; None: all slices):
    (phi_0, phi_K), {name: (len(rows), ...)}, row r = subject rows[r]."""
    sampler = VoxelSampler(sax, 0, meta.cfg.inner_points, psf=psf, norm=norm, device=device, seed=seed,
                           holdout=holdout, subjects=rows)
    out = reptile.adapt(meta, meta.net, sampler, len(rows), amp_dtype, device, psf.k)
    sampler.close()
    return out


def main():
    args, explicit = run.parse_args(build_parser())
    found = run.find_run(args.out_root, args.run_name) if args.resume else None
    size = None if found else plan_size(args)             # the default width; names the folder compr_<c>
    run_dir, ckpt_dir, resume, stored = run.start(args, explicit, PATH_ARGS,
                                                  found or run.new_run_dir(args.out_root, size, args.run_name, args.name_suffix))
    save_epochs = run.checkpoint_epochs(args)
    if stored and "size" in stored:                       # resumed: the run's width and its sizing record
        size = stored["size"]
    elif size is None:                                    # an existing folder without last.pt, started afresh
        size = plan_size(args)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    amp_dtype, _, precision = runtime.setup_precision(args.precision, args.activation)

    selection = subjects.run_selection(args, run_dir, resume is not None, val=True)
    load = dict(frames=args.frames, device=args.data_device, workers=args.workers, la_views=parse_la_views(args.la_views))
    use_val_video = args.video_split == "val" and selection.get("val")
    n_video = (args.video_subjects if args.volume_eval else 0)
    train = SaxSet(args.data_dir, selection["train"]["subjects"], **load,
                   la_subjects=[] if use_val_video else range(min(n_video, selection["train"]["n_subjects"])))
    val = SaxSet(args.data_dir, selection["val"]["subjects"], **load) if selection.get("val") else None
    print(f"run {run_dir}; precision {precision}\ntrain: {train.summary()}"
          + (f"\nval: {val.summary()}" if val else "\nval: none (--val-n-subjects 0)"))
    norm = coords.CoordNorm(train.radius_mm)
    psf = psf_lib.from_args(args)
    print(f"coordinates: {norm.describe()}; {psf.describe()}")
    hold = evaluation.held_out(args.holdout_every)        # validation: slices left out of the inner loop
    video_sax = val if args.video_split == "val" and val is not None else train
    video_rows = list(range(min(args.video_subjects, len(video_sax)))) if args.volume_eval else []

    print(sizing.describe(size))
    if args.inner_lr is None:                             # the recipe's fine-tuning lr for the network's compression
        args.inner_lr = recipe.lr_for(recipe.compression(size))
    cfg, mcfg = models.model_config(args), reptile.reptile_config(args)
    meta = reptile.MetaLearner(models.INR(cfg), mcfg).to(device)
    B = min(args.subjects_per_batch, len(train)) if args.subjects_per_batch > 0 else len(train)
    steps_per_epoch = math.ceil(len(train) / B)
    ocfg = optim.config(args)                             # the outer optimiser: Adam, or Muon (hidden matrices) + Adam
    opts = optim.build(ocfg, [meta.net.params[k] for k in models.hidden_keys(meta.net)], meta.parameters(), args.lr,
                       device)
    total_steps = args.max_steps or args.epochs * steps_per_epoch
    if args.max_steps and args.max_steps > args.epochs * steps_per_epoch:
        raise SystemExit(f"--max-steps {args.max_steps} needs --epochs >= {math.ceil(args.max_steps / steps_per_epoch)} "
                         f"({steps_per_epoch} outer steps per epoch)")
    save_steps = sorted(set(args.save_steps or []))
    if save_steps:
        save_epochs = []                                  # step checkpoints replace the epoch ones
    scheds = [torch.optim.lr_scheduler.LambdaLR(o, runtime.lr_factor(args, total_steps)) for o in opts]
    n_params = sum(p.numel() for p in meta.net.params.values())
    config = dict(vars(args), precision_resolved=precision, coord_norm=norm.to_dict(), psf=psf_lib.to_dict(psf), size=size,
                  model=asdict(cfg), reptile=asdict(mcfg), data_prep=train.prep["prep"], data_bytes=train.nbytes,
                  n_params=n_params, n_train=len(train), steps_per_epoch=steps_per_epoch,
                  checkpoint_epochs=save_epochs, checkpoint_steps=save_steps, total_steps=total_steps)
    config["hardware"] = hardware.record(device)
    files.write_json(config, run_dir / "config.json")
    if resume is None:                                    # a fresh start: a new hardware record
        (run_dir / hardware.FILE).unlink(missing_ok=True)
    hardware.add_segment(run_dir, device, start_step=resume["step"] if resume else 0)
    lrs = reptile.inner_lr_factors(mcfg)
    print(f"{models.describe(meta.net)}; {steps_per_epoch} outer steps per epoch, {total_steps} in all ({B} subjects x "
          f"{mcfg.inner_steps} inner steps of {mcfg.inner_points} voxels x {psf.k} PSF samples, inner "
          f"{mcfg.inner_optimizer} lr {mcfg.inner_lr:g} x {mcfg.inner_lr_schedule} schedule: {mcfg.inner_lr * lrs[0]:.3g}"
          f" at the first inner step, {mcfg.inner_lr * max(lrs):.3g} peak, {mcfg.inner_lr * lrs[-1]:.3g} at the last); "
          + (f"checkpoint steps {', '.join(map(str, save_steps))}" if save_steps else
             f"checkpoint epochs {'0, ' if args.save_init else ''}{', '.join(map(str, save_epochs))}")
          + f"\nouter {optim.describe(ocfg, opts, args.lr)}, {args.lr_schedule} schedule to {args.lr_min_factor:g} x lr "
            f"over {total_steps} steps")

    epoch, step, train_seconds = 0, 0, 0.0
    if resume is not None:
        meta.load_state_dict(resume["model"])
        optim.load_state_dicts(opts, resume["optimizer"])
        for s, st in zip(scheds, resume["scheduler"] if isinstance(resume["scheduler"], list) else [resume["scheduler"]]):
            s.load_state_dict(st)
        epoch, step, train_seconds = resume["epoch"], resume["step"], resume["train_seconds"]
        torch.set_rng_state(resume["rng"]["torch"])
    sampler = VoxelSampler(train, B, mcfg.points_per_subject, psf=psf, norm=norm, device=device, seed=args.seed,
                           epoch_order=True, start_step=step)
    wb = WandbLogger(args, run_dir, config, resume.get("wandb_id") if resume else None, baseline="metalearn",
                     job_type="meta-train")
    logs = {k: files.CSVLog(run_dir / f"log_{k}.csv") for k in ("train", "val", "volume")}
    val_ev = None if val is None else evaluation.Evaluator(val, args.holdout_every, ("psnr", "ssim"), device,
                                                           eval_frame_stride=args.val_frame_stride, seed=args.seed)
    render_kw = dict(psf=psf, norm=norm, device=device, amp_dtype=amp_dtype, chunk=args.render_points)
    if video_rows:
        print(f"whole-subject evaluation every {args.eval_every} epochs: "
              f"{', '.join(video_sax.subjects[r] for r in video_rows)} ({'val' if video_sax is val else 'train'})")

    def validate() -> dict:
        """theta and the K inner steps from theta on the validation subjects' fitted slices -> the Evaluator's metrics
        of both, suffixed _init / _adapted."""
        rows = list(range(len(val)))
        phi0, phi = adapted(meta, val, rows, hold, psf, norm, args.seed + 1, amp_dtype, device)
        out = {}
        for tag, p in (("init", phi0), ("adapted", phi)):
            summary, _ = val_ev(volume_eval.renderer(meta.net, p, val, **render_kw))
            out.update({f"{k}_{tag}": v for k, v in summary.items()})
        return out

    def evaluate_volumes() -> tuple[list[dict], dict]:
        """Whole-subject evaluation of the video subjects: theta and the K inner steps from theta (on their slices;
        validation subjects without the hold-outs) render every SAX slice and long-axis view at every loaded frame.
        Returns per-subject PSNR rows and {subject: output files}."""
        phi0, phi = adapted(meta, video_sax, video_rows, hold if video_sax is val else None, psf, norm, args.seed + 2,
                            amp_dtype, device)
        row_of = {si: r for r, si in enumerate(video_rows)}.__getitem__
        renders = [("meta-learned init", volume_eval.renderer(meta.net, phi0, video_sax, row_of, **render_kw)),
                   (f"after {mcfg.inner_steps} inner steps",
                    volume_eval.renderer(meta.net, phi, video_sax, row_of, **render_kw))]
        rows, outputs = [], {}
        for si in video_rows:
            sid = video_sax.subjects[si]
            r = volume.evaluate_subject(video_sax, si, renders, device, run_dir / sid / "videos" / f"epoch{epoch:05d}",
                                        fps=args.video_fps, scale=args.video_scale,
                                        nifti_dir=run_dir / sid / "predictions" if args.save_nifti else None)
            row = dict(epoch=epoch, subject=sid)
            for (label, _), key in zip(renders, ("meta_init", "adapted")):
                row[f"psnr_{key}"] = r["psnr"][label]
                if r["psnr_la"]:
                    row[f"psnr_la_{key}"] = r["psnr_la"][label]
            rows.append(row)
            outputs[sid] = r["files"]
        return rows, outputs

    def state(full: bool) -> dict:
        d = dict(epoch=epoch, step=step, train_seconds=train_seconds, model_config=asdict(cfg), reptile_config=asdict(mcfg),
                 coords=norm.to_dict(), psf=psf_lib.to_dict(psf), frames=args.frames,
                 model={k: v.detach().cpu() for k, v in meta.state_dict().items()}, subjects=train.subjects)
        if full:
            d.update(optimizer=optim.state_dicts(opts), scheduler=[s.state_dict() for s in scheds], wandb_id=wb.id,
                     rng=dict(torch=torch.get_rng_state()))
        return d

    def save_step_checkpoint():
        files.atomic_save(state(full=False), ckpt_dir / f"step_{step:07d}.pt")
        print(f"  checkpoint step {step} (epoch {epoch})", flush=True)

    def end_of_epoch(checkpoint: bool, final: bool = False):
        """Checkpoint, validation and whole-volume evaluation (every --eval-every epochs) and last.pt, as due at the
        current epoch (final: the run's last, possibly partial, epoch)."""
        if checkpoint:
            files.atomic_save(state(full=False), ckpt_dir / f"epoch_{epoch:05d}.pt")
            print(f"  checkpoint epoch {epoch}")
        if epoch % args.eval_every == 0 and val_ev is not None:
            t = time.perf_counter()
            r = validate()
            logs["val"].write(dict(epoch=epoch, step=step, train_seconds=train_seconds, **r))
            wb.log({"epoch": epoch, "step": step, **{f"val/{k}": v for k, v in r.items()}})
            print(f"  val epoch {epoch} ({time.perf_counter() - t:.1f} s): " + ", ".join(
                f"{k} {v:.4g}" for k, v in r.items()))
        if epoch % args.eval_every == 0 and video_rows:
            t = time.perf_counter()
            rows, outputs = evaluate_volumes()
            logs["volume"].write(rows)
            log = {"epoch": epoch, "step": step}
            for r in rows:
                log.update({f"volume/{r['subject']}/{k}": v for k, v in r.items() if k.startswith("psnr")})
                log.update(wb.media(outputs[r["subject"]], r["subject"], f"epoch {epoch}: ground truth | meta-learned "
                                                                         f"init | after {mcfg.inner_steps} inner steps"))
            wb.log(log)
            print(f"  volume epoch {epoch} ({time.perf_counter() - t:.1f} s): " + ", ".join(
                f"{r['subject']} init -> adapted: SAX {r['psnr_meta_init']:.2f} -> {r['psnr_adapted']:.2f} dB"
                + (f", LA {r['psnr_la_meta_init']:.2f} -> {r['psnr_la_adapted']:.2f} dB" if "psnr_la_adapted" in r
                   else "") for r in rows))
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            curves.plot_run(run_dir, f"metalearn {run_dir.parent.name}/{run_dir.name}")
        if epoch > 0 and (epoch % args.resume_every == 0 or epoch == args.epochs or final):
            files.atomic_save(state(full=True), ckpt_dir / "last.pt")

    if resume is None:
        end_of_epoch(checkpoint=args.save_init)           # epoch 0: init checkpoint and the untrained evaluation
        if 0 in save_steps:
            save_step_checkpoint()

    def log_epoch(batch_stats: list[torch.Tensor], seconds: float):
        """Mean and std over the epoch's outer steps of the per-step metrics -> log_train.csv and W&B (train/*)."""
        s = torch.stack(batch_stats).double()             # (steps, 3): MSE at theta, before the last inner step, |g|
        per_step = dict(psnr_theta=-10 * torch.log10(s[:, 0].clamp_min(1e-12)),
                        psnr_inner_last=-10 * torch.log10(s[:, 1].clamp_min(1e-12)), grad_norm=s[:, 2])
        row = dict(epoch=epoch, step=step, train_seconds=train_seconds, **optim.learning_rates(opts, ocfg))
        for k, v in per_step.items():
            row[f"{k}_mean"] = float(v.mean())
            row[f"{k}_std"] = float(v.std()) if len(v) > 1 else 0.0
        row.update(steps_per_s=len(batch_stats) / seconds,
                   voxels_per_s=len(batch_stats) * B * mcfg.points_per_subject / seconds)
        if device.type == "cuda":
            row["gpu_mem_gb"] = torch.cuda.max_memory_allocated(device) / 2 ** 30
        logs["train"].write(row)
        wb.log({"epoch": epoch, "step": step,
                **{f"train/{k}": v for k, v in row.items() if k not in ("step", "epoch")}})
        print(f"epoch {epoch:>5d} | step {step:>7d} | {train_seconds:7.0f} s | batch PSNR at theta "
              f"{row['psnr_theta_mean']:6.2f} -> before inner step {mcfg.inner_steps} {row['psnr_inner_last_mean']:6.2f} "
              f"+- {row['psnr_inner_last_std']:.2f} dB | pseudo-grad norm {row['grad_norm_mean']:.3g} | "
              f"{row['steps_per_s']:5.2f} outer steps/s", flush=True)

    fwd = runtime.maybe_compile(meta.net, args.compile, device, dynamic=True)
    t0 = time.perf_counter()
    reached = lambda: args.max_steps > 0 and step >= args.max_steps   # noqa: E731
    while epoch < args.epochs and not reached():
        batch_stats = []                                  # per outer step (MSE at theta, last inner MSE, |g|), on GPU
        for _ in range(steps_per_epoch):
            batch_stats.append(reptile.meta_step(meta, fwd, sampler.next(), opts, scheds, amp_dtype, device,
                                              args.clip_grad, psf.k))
            step += 1
            if step in save_steps:                        # exactly at the outer step, also within an epoch
                save_step_checkpoint()
            if reached():
                break
        epoch += 1
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds = time.perf_counter() - t0
        train_seconds += seconds
        log_epoch(batch_stats, seconds)
        end_of_epoch(checkpoint=epoch in save_epochs, final=reached())
        t0 = time.perf_counter()
    sampler.close()
    (run_dir / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    wb.finish()
    print(f"done: {epoch} epochs, {step} outer steps, {train_seconds:.0f} s of meta-training; checkpoints in "
          f"{ckpt_dir}")


if __name__ == "__main__":
    main()
