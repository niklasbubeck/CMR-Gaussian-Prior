"""
Script 2 of 2: fine-tune every checkpoint of a meta_train.py run on unseen subjects -- each subject gets its own copy
of the network, initialised at the checkpoint's meta-learned theta and optimised on its slices (minus the hold-outs)
through the PSF forward model -- and evaluate along the way, so quality can be compared over meta-training epochs x
fine-tuning steps.

Subjects: --start-index / --n-subjects (default: all) of the --split list (val, default, or test) as stored by the
training run (its subjects.json; <data-dir>/{val,test}_subjects.txt at training time), disjoint from its training
subjects (shared/subjects.py); exactly these are loaded, with the training run's frames, coordinates and (by
default) PSF. The selection is recorded in <out>/subjects.json. The metric
code, the evaluation arguments and the checkpoint loop are in shared/evaluation.py; this script supplies
the per-subject fitting and the rendering with per-subject weights (volume_eval.renderer).

For each meta-training checkpoint epoch_<e>.pt (oldest first; --ckpts / --ckpt-stride to choose; epoch 0 is the
random-initialisation baseline), the subjects' weights start at theta and are optimised for --steps steps: each
step draws --points-per-subject region voxels (x --psf-samples PSF samples) of --subjects-per-batch subjects (0: all)
with shared.sampler.VoxelSampler, and updates only those subjects' weights, each with its own optimiser state
(reptile.SubjectOptimizer; --optimizer adam | sgd | muon). The defaults are the single-subject recipe
(shared/recipe.py: Adam, lr 1e-3 with a warm-up and a cosine decay to 1e-5 over 5k steps), so fine-tuning epoch 0
is the single-subject baseline, and every checkpoint is followed for as long as that baseline trains: how long the
meta-learned prior keeps its advantage. At step 0 (theta itself), at the --eval-steps (default: log-spaced 1, 3, 10,
30, ... and the run's inner-step count K, the horizon theta was meta-trained for), every --save-every steps and at the
last step the weights are evaluated (and, after step 0, saved):
  psnr, ssim                   rendering vs the acquired slices used for fitting (every --eval-frame-stride-th frame),
                               over the sampling region, per subject on the [0, 1] scale, then averaged over subjects
  *_holdout, *_holdout_linear  SAX slices withheld from fitting (--holdout every2 | every<K> | K | stride<K> | keep<N>) and their linear-
                               interpolation reference (cardiac_eval.holdout)
  *_la (psnr, ssim, lpips)     the long-axis views (--la-views; never fitted), rendered through the LA PSF
  fid[_<ext>]_<set>, kid[_<ext>]_<set>
                               features (--fid-extractors: Inception by default, or torch-fidelity-med's medical ones)
                               of the rendered images vs the real acquired images of the same subjects (every
                               --fid-frame-stride-th frame), pooled over the subjects: recon, holdout, holdout_linear,
                               interp (planes halfway between adjacent SAX slices, no ground truth) vs the real SAX
                               slices, la vs the real LA views
  (cardiac_eval: [0, 1] intensities; PSNR over the sampling region only, SSIM / LPIPS / FID / KID on whole images black
  outside it -- ground truth included)
  fit_loss, fit_psnr_batch     mean training MSE / batch PSNR since the previous evaluation
(shared.evaluation.Evaluator, over the sampling region; coordinates through the run's shared.coords.CoordNorm.)

Output (<train-run>/<name>/, default name finetune_<split>_s<start-index>_n<n-subjects>_ho-<holdout>):
  at the last step of each checkpoint: <subject>/epoch_<e>/videos/ (SAX, LA and in-between-plane stills (ED-only) or
  videos (cine) of every subject, --video-subjects) and .../predictions/ (NIfTI renderings of every subject;
  --save-nifti, default true);
  per subject <subject>/epoch_<e>/: step_<m>.pt (its weights), metrics.csv, videos/, predictions/, previews;
  config.json, subjects.json, learning_curves.png; epoch_<e>/ (per-subject weights), epoch_<e>/metrics.csv, epoch_<e>/metrics_subjects.csv,
  epoch_<e>/preview_step_<m>.png (--previews), epoch_<e>/DONE;
  metrics.csv / metrics_subjects.csv (all checkpoints, one row per checkpoint x step) and <metric>_grid.csv
  (meta-training epoch x fine-tuning step) for psnr, ssim, psnr_holdout, fid_interp, kid_interp, rebuilt after each
  checkpoint.
W&B (shared/evaluation.py finetune_wandb): one run in the meta-training run's group; per checkpoint, at the last
fine-tuning step, eval/* (mean and std over the subjects) and every subject's stills / videos against the epoch.
Finished checkpoints are skipped, so rerunning continues where it stopped. --watch keeps polling for new checkpoints
until the meta-training run's DONE marker appears (run it alongside meta_train.py, e.g. on a second GPU). --eval-only
re-evaluates the saved weights (e.g. with other metrics) without fitting.

Usage: python metalearn/finetune.py --train-run DIR [--split val|test] [--start-index 0] [--n-subjects 20] [--steps N] [--save-every N]
         [--holdout every2] [options, see --help]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))       # repository root: implicit_baselines.shared
from implicit_baselines.shared import coords, evaluation, files, metrics, optim, psf as psf_lib, recipe, runtime, subjects  # noqa
from implicit_baselines.shared.sampler import VoxelSampler  # noqa: E402
from implicit_baselines.shared.run import locate_run  # noqa: E402
from implicit_baselines.shared.sax import SaxSet, parse_la_views  # noqa: E402

import common  # noqa: E402
import models  # noqa: E402
import reptile  # noqa: E402
import volume_eval  # noqa: E402

EVAL_STEPS = (1, 3, 10, 30, 100, 300, 1000, 3000, 10_000, 30_000)    # default evaluations besides --save-every and K


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    evaluation.add_finetune_args(ap, "meta_train.py", "weights")
    psf_lib.add_psf_args(ap, inherit=True)
    g = ap.add_argument_group("fitting")
    g.add_argument("--steps", type=int, default=recipe.STEPS,
                   help="Fine-tuning steps per checkpoint (the single-subject recipe's). Default: %(default)s")
    g.add_argument("--save-every", type=int, default=recipe.EVAL_EVERY,
                   help="Save + evaluate interval. Default: %(default)s")
    g.add_argument("--eval-steps", type=runtime.int_list, default=None,
                   help="Further comma-separated steps to evaluate (and save). Default: "
                        + ", ".join(map(str, EVAL_STEPS)) + " and the run's inner-step count K (those <= --steps)")
    g.add_argument("--optimizer", choices=["adam", "sgd", "muon"], default="adam",
                   help="adam / sgd with --lr; muon: Muon on the hidden matrices, Adam on the rest. "
                        "Default: %(default)s")
    g.add_argument("--lr", type=float, default=None,
                   help="adam / sgd peak learning rate (muon: of the non-hidden weights). Default: the recipe's "
                        "(shared/recipe.py): 1e-3 (lower it for long runs of wide networks, which collapsed at 1e-3)")
    optim.add_muon_args(g, inherit=True)
    runtime.add_schedule_args(g, schedule=recipe.LR_SCHEDULE, warmup=None,
                              warmup_help=f"{100 * recipe.WARMUP_FRACTION:g} %% of --steps (the recipe)")
    g.add_argument("--subjects-per-batch", type=int, default=0, help="0 = all subjects every step. Default: %(default)s")
    g.add_argument("--points-per-subject", type=int, default=None,
                   help="Default: the meta-training run's --inner-points")
    evaluation.add_eval_args(ap)
    common.add_runtime_args(ap, inherit=True)
    return ap


def main():
    args = build_parser().parse_args()
    run = locate_run(args.train_run)                   # a path, or <out-root>/<name> of a compr_* run
    targs = json.loads((run / "config.json").read_text())
    out, data_dir, selection = subjects.finetune_selection(args, run)    # out: <run>/finetune_<split>_s<i>_n<n>_ho-<holdout>
    if args.lr is None:                                   # the recipe's learning rate for the run's compression
        args.lr = recipe.lr_for(recipe.compression(targs["size"]))
        warning = recipe.long_run_warning(args.lr, recipe.compression(targs["size"]), args.steps)
        if warning:
            print(warning, flush=True)
    if args.warmup_steps is None:
        args.warmup_steps = recipe.warmup_for(args.steps)
    ids = selection["eval"]["subjects"]
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    amp_dtype, _, precision = runtime.setup_precision(args.precision or targs["precision_resolved"],
                                                      targs["activation"])
    points = args.points_per_subject or targs.get("inner_points") or targs["support_points"]  # (older MAML runs)
    eval_steps = set(args.eval_steps if args.eval_steps is not None else [*EVAL_STEPS, targs["inner_steps"]])
    eval_steps = {s for s in eval_steps if 0 < s <= args.steps}

    K = args.holdout_every
    hold = evaluation.held_out(K)
    psf = psf_lib.from_args(args, targs["psf"])
    norm = coords.CoordNorm.from_dict(targs["coord_norm"])            # the run's input map
    sax = SaxSet(data_dir, ids, targs["frames"], args.data_device, args.workers, la_views=parse_la_views(args.la_views))
    print(f"fine-tuning {out}\nsubjects: {sax.summary()}\ncoordinates: {norm.describe()}; {psf.describe()}")
    files.write_json(dict(args=vars(args), subjects=ids, precision=precision, points_per_subject=points,
                          eval_steps=sorted(eval_steps), psf=psf_lib.to_dict(psf), coord_norm=norm.to_dict(),
                          frames=targs["frames"]), out / "config.json")
    ev = evaluation.Evaluator.from_args(sax, args, device)
    wb = None if args.eval_only else evaluation.finetune_wandb(args, run, out, "metalearn",
                                                               {**vars(args), "subjects": ids, "train_run_dir": str(run)})
    meta = fwd = None

    def load_model(ck) -> None:
        nonlocal meta, fwd
        if meta is None:                      # one instance for all checkpoints (a compiled step is reused)
            meta = reptile.MetaLearner(models.INR(models.ModelConfig.from_dict(ck["model_config"])),
                                       reptile.ReptileConfig.from_dict(ck.get("reptile_config", {}))).to(device)
            fwd = runtime.maybe_compile(meta.net, args.compile, device, dynamic=True)
            print(models.describe(meta.net))
        meta.load_state_dict(ck["model"])

    def evaluate(k, ck, step, params, tdir, head, rows, subj_rows, outputs: bool = False):
        """Evaluate per-subject weights, append the rows, rewrite the checkpoint's metric files; outputs: also the
        whole-subject videos / stills / NIfTI (evaluation.save_fitted)."""
        t_eval = time.perf_counter()
        render = volume_eval.renderer(meta.net, params, sax, psf=psf, norm=norm, device=device,
                                      amp_dtype=amp_dtype, chunk=args.eval_chunk)
        summary, srows = ev(render)
        if args.previews:
            ev.preview(render, evaluation.subject_dir(out, ids[0], k) / f"preview_step{step:06d}.png")
        if outputs:
            evaluation.save_fitted(sax, render, "fitted", device, out, k, step, args)
        rows.append(dict(train_epoch=k, train_seconds=ck.get("train_seconds"), step=step, **head,
                         eval_time_s=time.perf_counter() - t_eval, **summary))
        subj_rows += [dict(train_epoch=k, step=step, **r) for r in srows]
        pd.DataFrame(rows).to_csv(tdir / "metrics.csv", index=False)
        pd.DataFrame(subj_rows).to_csv(tdir / "metrics_subjects.csv", index=False)
        evaluation.write_subject_metrics(out, k, subj_rows)
        evaluation.report(k, step, summary)

    def fit_checkpoint(k: int, path: Path) -> None:
        ck = files.load_ckpt(path)
        load_model(ck)
        tdir = out / f"epoch_{k:05d}"
        tdir.mkdir(exist_ok=True)
        torch.manual_seed(args.seed)                      # same batches for every checkpoint
        params = reptile.expand(dict(meta.net.params), len(ids))
        opt = reptile.SubjectOptimizer(params, args.optimizer, args.lr, muon=optim.config(args, targs),
                                       muon_keys=models.hidden_keys(meta.net))
        f = runtime.lr_factor(args, args.steps)
        sampler = VoxelSampler(sax, args.subjects_per_batch, points, psf=psf, norm=norm, device=device,
                               seed=args.seed, holdout=hold)
        rows, subj_rows, acc, n_acc, fit_time = [], [], torch.zeros((), device=device), 0, 0.0
        evaluate(k, ck, 0, params, tdir, {}, rows, subj_rows)        # step 0: theta itself
        t_seg = time.perf_counter()
        for step in range(1, args.steps + 1):
            acc += reptile.fit_step(fwd, params, opt, sampler.next(), f(step - 1), amp_dtype, device, psf.k)
            n_acc += 1
            if step % args.save_every and step != args.steps and step not in eval_steps:
                continue
            fit_mse = float(acc / n_acc)
            fit_time += time.perf_counter() - t_seg
            for si, sid in enumerate(ids):                # each subject's weights in its own folder
                files.atomic_save(dict(train_epoch=k, step=step, subject=sid, holdout_every=K,
                                       params={n: v[si].cpu() for n, v in params.items()}),
                                  evaluation.subject_dir(out, sid, k) / f"step_{step:06d}.pt")
            evaluate(k, ck, step, params, tdir, dict(fit_loss=fit_mse, fit_psnr_batch=metrics.psnr(fit_mse),
                                                     fit_time_s=fit_time, lr=args.lr * f(step - 1)), rows, subj_rows,
                     step == args.steps)
            acc.zero_()
            n_acc, t_seg = 0, time.perf_counter()
        sampler.close()
        (tdir / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))

    def eval_saved(k: int, path: Path) -> None:
        tdir = out / f"epoch_{k:05d}"
        saved = sorted(evaluation.subject_dir(out, ids[0], k).glob("step_*.pt"))
        if not saved:
            return
        ck = files.load_ckpt(path)
        load_model(ck)
        old = pd.read_csv(tdir / "metrics.csv") if (tdir / "metrics.csv").exists() else None
        rows, subj_rows = [], []
        evaluate(k, ck, 0, reptile.expand(dict(meta.net.params), len(ids)), tdir, {}, rows, subj_rows)
        for p in saved:                                   # each subject's weights, stacked again
            parts = [files.load_ckpt(evaluation.subject_dir(out, sid, k) / p.name, device) for sid in ids]
            if any(s.get("holdout_every", 0) != K for s in parts):
                print(f"{p.name}: fitted with other hold-outs, skipped")
                continue
            params = {n: torch.stack([s["params"][n] for s in parts]) for n in parts[0]["params"]}
            evaluate(k, ck, parts[0]["step"], params, tdir, {}, rows, subj_rows)
        fit_cols = [c for c in ("fit_loss", "fit_psnr_batch", "fit_time_s") if old is not None and c in old]
        if fit_cols:                                      # keep the fitting statistics of the original run
            df = pd.DataFrame(rows).merge(old[["step", *fit_cols]], on="step", how="left")
            df.to_csv(tdir / "metrics.csv", index=False)

    evaluation.process_checkpoints(args, run, out, fit_checkpoint, eval_saved, wb, ids)


if __name__ == "__main__":
    main()
