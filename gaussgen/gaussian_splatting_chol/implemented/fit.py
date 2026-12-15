"""
Fit the Cholesky Gaussian field (implemented/train.py) to the SAX stack (end-diastole) of each subject of
a cohort, one after another, and evaluate and log it with the repository's shared conventions (cardiac_eval, README
there) -- the same data, metrics, images and W&B naming as the INR baselines (implicit_baselines/):

  data        cardiac_eval.sax.SaxSet: the preprocessed SAX stack in [0, 1] (uint8 / 255), its sampling region
              (SAX_region), the affine (the Gaussians live in world mm), the long-axis views for evaluation only;
              subjects from the split lists (--split / --start-index / --n-subjects, or --subjects)
  fit         fit_stack on the region voxels of the kept slices (--holdout: none, every2 as the evaluation
              protocol, stride<K>, keep<N>; cardiac_eval.holdout): --num-gaussians, --steps, the slice-profile PSF applied analytically (--psf on|off, default
              on), the render mode (--render pou: partition of unity, the normalised mixture | additive: plain sum)
  evaluation  at step 0, then --first-eval-step x 2^k up to the last step, every --eval-every steps and at the end:
              cardiac_eval.evaluation.Evaluator through render.py (--eval-render splat: every Gaussian splatted
              onto each plane, the default; knn: legacy, the --eval-k nearest) -- PSNR over the region; SSIM and
              LPIPS on whole images, black outside the region; *_holdout and *_holdout_linear for held-out slices;
              *_la for the long-axis views; FID / KID features, pooled over the cohort only -> <subject>/log_eval.csv;
              the montages of cardiac_eval.volume (SAX slices, LA views, planes halfway between slices: GT |
              Gaussians, PSNR burnt in, held-out slices marked) -> <subject>/videos/ and W&B
  logging     <subject>/log_train.csv (every --log-every steps: batch loss and PSNR mean / std), learning_curves.png;
              one W&B run per subject (cardiac_eval.wandb_log), named by --baseline -- default GaussPoU_single_subject
              (--render pou) or GaussAdd_single_subject (--render additive), like INR_single_subject:
              job type and first tag, group = the experiment <baseline>/<config>/<run>; eval/*,
              train/*, image/*
  cohort      metrics.csv, metrics_subjects.csv, cohort_summary.csv (mean / std over the subjects; FID / KID pooled
              over them), learning_curves.png (cardiac_eval.cohort)

Output: <out-root>/<config>/<run-name>/, config = k<N>_<pou|additive>_<psf|nopsf>_ho-<holdout> (the --holdout
protocol: ho-none, ho-every2, ho-stride3, ...): config.json, subjects.json, the cohort statistics, <subject>/
(log_train.csv, log_eval.csv, learning_curves.png, videos/, features_final.pt, DONE).
A rerun with the same --run-name skips finished subjects.

Usage: python -m gaussgen.gaussian_splatting_chol.implemented.fit --data-dir DIR [--split val] [--n-subjects N]
         [--num-gaussians 4096] [--steps 3000] [--render pou|additive] [--psf on|off] [--holdout none|every2|stride<K>|keep<N>]
         [--eval-every 500] [--wandb online|offline|disabled] [--out-root DIR] [--run-name NAME]
"""
from __future__ import annotations

import argparse
import ast
import os
import time
from dataclasses import asdict, fields as dataclass_fields, replace
from pathlib import Path

import torch

from cardiac_eval import cohort, curves, files, hardware, holdout as holdout_lib, subjects, volume
from cardiac_eval.cli import str2bool
from cardiac_eval.evaluation import PRINTED, Evaluator, add_eval_args, make_extractors
from cardiac_eval.metrics import psnr_from_mse
from cardiac_eval.sax import SaxSet, parse_la_views
from cardiac_eval.wandb_log import WandbRun, add_wandb_args, experiment_name, subject_mode

from .ellipses import save_ellipses
from .render import LEGACY_K, METHODS, psf_of, renderer
from . import train_splat
from .train import INIT_METHODS, TrainConfig, fit_stack

BASELINE = "gaussian_splatting_chol"                      # the package (results folder)
WANDB_NAMES = {"pou": "GaussPoU_single_subject", "additive": "GaussAdd_single_subject"}


def default_out_root() -> Path:
    return Path(os.environ.get("UKBB_OUT_ROOT", Path.home() / "Documents" / "results" / "Gauss_prior")) / BASELINE


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subjects.add_data_args(ap, single=True)
    g = ap.add_argument_group("paths")
    g.add_argument("--out-root", type=Path, default=default_out_root(), help="Default: %(default)s (env UKBB_OUT_ROOT)")
    g.add_argument("--run-name", default=None, help="Default: the start time, YY.MM.DD-HH.MM.SS")
    g.add_argument("--config-name", default=None,
                   help="The folder between --out-root and the run (<out-root>/<config-name>/<run-name>). Default: "
                        "k<N>_<render>_<psf|nopsf>_ho-<holdout>[_splat]")
    g = ap.add_argument_group("fit (implemented/train.py TrainConfig)")
    g.add_argument("--num-gaussians", type=int, default=TrainConfig.num_gaussians, help="Default: %(default)s")
    g.add_argument("--steps", type=int, default=TrainConfig.max_epochs, help="Optimiser steps. Default: %(default)s")
    g.add_argument("--lr-scale", type=float, default=TrainConfig.lr_scale,
                   help="Multiplies every parameter group's initial lr. Default: %(default)s")
    g.add_argument("--scheduler", choices=("exponential", "cosine", "linear", "constant"),
                   default=TrainConfig.scheduler_type,
                   help="Default: %(default)s")
    g.add_argument("--lr-final-factor", type=float, default=TrainConfig.lr_final_factor,
                   help="Decay each group to this fraction of its initial lr (cosine / exponential). Default: "
                        "%(default)s")
    g.add_argument("--warmup-steps", type=int, default=TrainConfig.warmup_steps,
                   help="Linear lr warm-up steps. Default: %(default)s")
    g.add_argument("--trainer", choices=("voxel", "splat"), default="voxel",
                   help="voxel: voxels drawn from the whole stack, each the sum of its K nearest Gaussians (train.py); "
                        "splat: whole SAX slices per step, every Gaussian splatted onto them (train_splat.py; "
                        "config folder suffix _splat). Default: %(default)s")
    g.add_argument("--slices-per-step", type=int, default=train_splat.SplatConfig.slices_per_step,
                   help="--trainer splat: SAX slices per step (batch_voxels // n pixels each). Default: %(default)s")
    g.add_argument("--render", choices=("pou", "additive"), default="pou",
                   help="pou: partition of unity (the normalised mixture, the original); additive: plain sum. "
                        "Default: %(default)s")
    g.add_argument("--init", choices=INIT_METHODS, default=TrainConfig.init,
                   help="Initialisation: image = from the image, by --render (pou: the original, seeds by gradient "
                        "and intensity, each intensity the image value at its centre; additive: seeds where the image "
                        "is bright, amplitudes solved for the plain sum), or random (means uniform in the sampling region's "
                        "volume, isotropic sigma = random_init_scale x the neighbour distance, off-diagonal Cholesky "
                        "entries random_init_offdiag x N(0, 1) x the diagonal, intensities uniform in the image's range "
                        "-- additive: / the mean overlap with random_init_norm; set them with --set; config folder "
                        "suffix _randinit, W&B name suffix _randinit). Default: %(default)s")
    g.add_argument("--additive-init-iters", type=int, default=TrainConfig.additive_init_iters,
                   help="Amplitude iterations (ISRA) of the additive initialisation; 0: the image value at each "
                        "centre. Default: %(default)s")
    g.add_argument("--region-reg", type=float, default=TrainConfig.region_reg,
                   help="Weight of the penalty keeping the Gaussian means near the sampling region: x mean "
                        "relu(distance - margin)^2 (mm^2); 0 = off. Default: %(default)s")
    g.add_argument("--region-margin-mm", type=float, default=TrainConfig.region_margin_mm,
                   help="Free distance of that penalty. Default: half the slice spacing")
    g.add_argument("--set", action="append", default=[], metavar="FIELD=VALUE",
                   help="Any other TrainConfig field (repeatable), e.g. --set K=64 --set lr_mus=0.2; the value is "
                        "a Python literal (else a string). Applied last, over the options above")
    g.add_argument("--psf", type=str2bool, default=True, metavar="BOOL",
                   help="The slice-profile PSF, applied analytically (off only for debugging / ablations). "
                        "Default: %(default)s")
    g.add_argument("--psf-thickness-mm", type=float, default=TrainConfig.psf_thickness_mm, help="Default: %(default)s")
    g.add_argument("--psf-la-thickness-mm", type=float, default=TrainConfig.psf_la_thickness_mm,
                   help="Long-axis views (evaluation). Default: %(default)s")
    g.add_argument("--psf-inplane-fwhm", type=float, default=TrainConfig.psf_inplane_fwhm_px,
                   help="In-plane FWHM in pixels. Default: %(default)s")
    g.add_argument("--knn", choices=("structured_voronoi", "voronoi", "knn", "torch"), default=TrainConfig.knn_type,
                   help="Neighbour index of the fit (the FAISS ones need GPU FAISS; torch: exact, the automatic "
                        "fallback). Default: %(default)s")
    g.add_argument("--compile", choices=("auto", "on", "off"), default="auto",
                   help="torch.compile (auto: with Triton). Default: %(default)s")
    g.add_argument("--amp", type=str2bool, default=TrainConfig.amp, metavar="BOOL",
                   help="Mixed precision (on disables the CUDA-graph step). Default: %(default)s")
    g.add_argument("--print-every", type=int, default=TrainConfig.print_every,
                   help="Progress line every N steps (each one synchronises the GPU); 0 = none, the fastest. "
                        "Default: %(default)s")
    g.add_argument("--seed", type=int, default=0, help="Default: %(default)s")
    g.add_argument("--baseline", default=None,
                   help="The W&B name of the runs (job type, first tag, group prefix). Default: by --render, "
                        "GaussPoU_single_subject (pou) or GaussAdd_single_subject (additive)")
    holdout_lib.add_holdout_args(g)
    g = ap.add_argument_group("evaluation and logging")
    g.add_argument("--eval-every", type=int, default=500, help="Default: %(default)s")
    g.add_argument("--eval-render", choices=METHODS, default="splat",
                   help="How every evaluation plane is rendered (render.py): splat = every Gaussian splatted onto the "
                        "plane, the training forward model of --trainer splat; knn = LEGACY, each pixel from its "
                        "--eval-k nearest Gaussians (truncated: under-reports dense / additive fits). "
                        "Default: %(default)s")
    g.add_argument("--eval-k", type=int, default=LEGACY_K,
                   help="Neighbours per pixel of --eval-render knn (legacy). Default: %(default)s")
    g.add_argument("--first-eval-step", type=int, default=1,
                   help="Evaluations at 0 and this x 2^k up to --steps (plus --eval-every and the end). "
                        "Default: %(default)s")
    g.add_argument("--log-every", type=int, default=100, help="log_train.csv rows. Default: %(default)s")
    g.add_argument("--video-subjects", type=int, default=-1,
                   help="Subjects (the first N; -1 = all) whose montages are saved and logged. Default: %(default)s")
    g.add_argument("--video-scale", type=float, default=1.0, help="Default: %(default)s")
    g.add_argument("--ellipses", choices=("ends", "all", "none"), default="ends",
                   help="The Gaussians' footprints as ellipses over the renderings (ellipses.py: SAX slices, planes "
                        "between them, long-axis views) of the video subjects: at step 0 and the last step (ends), "
                        "at every evaluation (all) or never. Default: %(default)s")
    g.add_argument("--save-nifti", type=str2bool, default=False, metavar="BOOL",
                   help="The final renderings as NIfTI in <subject>/predictions/. Default: %(default)s")
    add_eval_args(ap)
    add_wandb_args(ap.add_argument_group("Weights & Biases"))
    return ap


def parse_sets(items: list[str], cls=TrainConfig) -> dict:
    """--set FIELD=VALUE ... -> {field: value} (Python literals, else strings), checked against TrainConfig."""
    fields = {f.name for f in dataclass_fields(cls)}
    out = {}
    for item in items:
        key, sep, raw = item.partition("=")
        key = key.strip()
        if not sep or key not in fields:
            raise SystemExit(f"--set {item!r}: not FIELD=VALUE with a TrainConfig field")
        try:
            out[key] = ast.literal_eval(raw.strip())
        except (ValueError, SyntaxError):
            out[key] = raw.strip()
    return out


def save_gaussians(field, affine, path: Path) -> None:
    """The fitted Gaussians as <subject>/gaussians.npz, the keys of scripts/data/build_gaussian_dataset.py: mus (N, 3)
    world mm, L (N, 3, 3) lower Cholesky factor of the precision, cov (N, 3, 3) = P^-1, intensities (N, C) -- as
    fitted, PSF excluded --, the raw parameters (L_diag, L_offdiag, raw_intensities: reload exactly), psf_cov (3, 3) of
    the forward model, affine (4, 4) of the source stack."""
    import numpy as np
    with torch.no_grad():
        L = field.get_L_matrix().double()
        rec = dict(mus=field.mus, L=L, cov=torch.cholesky_inverse(L), intensities=field.intensities,
                   L_diag=field.L_diag, L_offdiag=field.L_offdiag, raw_intensities=field.raw_intensities,
                   psf_cov=field.psf_cov)
        rec = {k: v.detach().float().cpu().numpy() for k, v in rec.items()}
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, affine=np.asarray(affine, dtype=np.float64), **rec)
    os.replace(tmp, path)


def eval_steps(args) -> set[int]:
    out = {0, args.steps}
    s = args.first_eval_step
    while 0 < s < args.steps:
        out.add(s)
        s *= 2
    if args.eval_every > 0:
        out.update(range(args.eval_every, args.steps, args.eval_every))
    return out


def train_rows(history: dict, every: int) -> list[dict]:
    """log_train.csv: per window of `every` steps, the mean / std of the batch loss (MSE) and batch PSNR."""
    loss = torch.tensor(history["loss"], dtype=torch.float64)
    rows = []
    for end in range(every, len(loss) + every, every):
        w = loss[end - every:min(end, len(loss))]
        if not len(w):
            continue
        p = torch.tensor([psnr_from_mse(float(v)) for v in w], dtype=torch.float64)
        rows.append(dict(step=min(end, len(loss)), loss_mean=float(w.mean()), loss_std=float(w.std()) if len(w) > 1
                         else 0.0, psnr_mean=float(p.mean()), psnr_std=float(p.std()) if len(p) > 1 else 0.0))
    return rows


def fit_subject(args, cfg: TrainConfig, run_dir: Path, sid: str, position: int, extractors, device) -> None:
    sd = run_dir / sid
    sd.mkdir(parents=True, exist_ok=True)
    for f in ("log_train.csv", "log_eval.csv", cohort.FEATURES, hardware.FILE):   # a subject restarts from scratch
        (sd / f).unlink(missing_ok=True)
    hardware.add_segment(sd, device)
    torch.manual_seed(args.seed)
    sax = SaxSet(args.data_dir, [sid], "ed", str(device), 4, la_views=parse_la_views(args.la_views))
    S = sax.n_slices(0)
    img = torch.stack([sax.image(0, k, [0])[0] for k in range(S)], -1)[None].float()          # (1, X, Y, S) in [0, 1]
    region = torch.stack([sax.mask(0, k) for k in range(S)], -1).bool()                        # (X, Y, S)
    hold = holdout_lib.Holdout(args.holdout_every)
    held = hold.held(S)
    fit_region = region.clone()
    fit_region[..., held] = False                                    # held-out slices are never fitted
    print(f"\n[{position + 1}/{len(args.ids)}] subject {sid}: {sax.summary()}; held-out slices ({hold.spec}): {held}",
          flush=True)

    want = [m.strip() for m in args.metrics.split(",") if m.strip()]
    ev = Evaluator(sax, args.holdout_every, want, device, args.eval_frame_stride, args.fid_frame_stride,
                   args.fid_batch, args.kid_subsets, args.kid_subset_size, args.seed, extractors)
    psf = psf_of(cfg)
    video = args.video_subjects < 0 or position < args.video_subjects
    config, name = run_dir.parent.name, args.baseline
    wb = WandbRun(project=args.wandb_project, entity=args.wandb_entity,
                  group=args.wandb_group or experiment_name(name, run_dir), job_type=name,
                  name=f"{config}/{run_dir.name}/{sid}",
                  tags=[name, "fit", config, run_dir.name, "additive" if cfg.additive else "pou",
                        "psf" if cfg.use_psf else "nopsf", args.split or "subjects", *(["images"] if video else []),
                        *(t for t in args.wandb_tags.split(",") if t)],
                  mode=subject_mode(args, position), dir=sd, step_metric="step",     # first --wandb-subjects only
                  config=dict(vars(args), train_config=asdict(cfg), subject=sid, baseline=name,
                              experiment=experiment_name(name, run_dir), run_dir=str(run_dir)))
    eval_log = files.CSVLog(sd / "log_eval.csv")

    def on_eval(step: int, field, fit_seconds: float) -> None:
        t = time.perf_counter()
        final = step == cfg.max_epochs
        rend = renderer(field, psf=psf, method=args.eval_render, k=args.eval_k)
        summary, _ = ev(rend, distances=False)                        # FID / KID: pooled over the cohort only
        if final and ev.extractors:
            files.atomic_save(cohort.feature_record(ev), sd / cohort.FEATURES)
        row = dict(step=step, train_seconds=fit_seconds, **summary)
        eval_log.write(row)
        log = {"step": step, **{f"eval/{k}": v for k, v in row.items() if k != "step"}}
        nifti = args.save_nifti and final
        if video or nifti:
            r = volume.evaluate_subject(sax, 0, [("GS", rend)], device, sd / "videos" / f"step{step:07d}",
                                        scale=args.video_scale, video=video,
                                        nifti_dir=sd / "predictions" if nifti else None, held=held,
                                        title=f"{sid}, step {step} ({cfg.num_gaussians} Gaussians, "
                                              f"{field.render_mode}, {'PSF' if cfg.use_psf else 'no PSF'})")
            log.update(wb.media(r["files"], sid, f"step {step}"))
        if video and args.ellipses != "none" and (final or step == 0 or args.ellipses == "all"):
            e = save_ellipses(sax, 0, field, rend, psf, sd / "videos" / f"step{step:07d}", scale=args.video_scale,
                              title=f"{sid}, step {step} ({cfg.num_gaussians} Gaussians, {field.render_mode}, "
                                    f"{'PSF' if cfg.use_psf else 'no PSF'})")
            log.update(wb.media(e, f"{sid}_ellipses", f"step {step}, Gaussian footprints"))
        wb.log(log)
        curves.plot_run(sd, f"{name} {sid}: {config}/{run_dir.name}")
        print(f"  eval step {step} ({time.perf_counter() - t:.1f} s): " + "  ".join(
            f"{k} {row[k]:.4g}" for k in PRINTED if k in row), flush=True)

    fit = train_splat.fit_stack if args.trainer == "splat" else fit_stack
    res = fit(sd, img.to(device), sax.affine(0), cfg, device, region=fit_region.to(device), on_eval=on_eval,
                    eval_steps=eval_steps(args))
    save_gaussians(res["gs_raw"], sax.affine(0), sd / "gaussians.npz")
    rows = train_rows(res["history"], args.log_every)
    files.CSVLog(sd / "log_train.csv").write(rows)
    for r in rows:
        wb.log({"step": r["step"], **{f"train/{k}": v for k, v in r.items() if k != "step"}})
    curves.plot_run(sd, f"{name} {sid}: {config}/{run_dir.name}")
    cohort.mark_done(sd, cfg.max_epochs, res["fit_seconds"])
    wb.finish()
    print(f"subject {sid} done: {cfg.max_epochs} steps, {res['fit_seconds']:.0f} s of fitting, final PSNR over the fitted "
          f"voxels {res['final_psnr']:.2f} dB", flush=True)
    del res, ev, sax


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    if args.frames != "ed":
        raise SystemExit("the Gaussian fitter is static: --frames ed")
    args.baseline = args.baseline or WANDB_NAMES[args.render] + ("_randinit" if args.init == "random" else "")
    device = torch.device("cuda")
    Cfg = train_splat.SplatConfig if args.trainer == "splat" else TrainConfig
    extra = dict(slices_per_step=args.slices_per_step) if args.trainer == "splat" else {}
    cfg = Cfg(**extra, num_gaussians=args.num_gaussians, max_epochs=args.steps, use_psf=args.psf,
                      psf_thickness_mm=args.psf_thickness_mm, psf_la_thickness_mm=args.psf_la_thickness_mm,
                      psf_inplane_fwhm_px=args.psf_inplane_fwhm, additive=args.render == "additive",
                      knn_type=args.knn, compile=args.compile, amp=args.amp, save_checkpoints=False,
                      lr_scale=args.lr_scale, scheduler_type=args.scheduler, lr_final_factor=args.lr_final_factor,
                      warmup_steps=args.warmup_steps, init=args.init, additive_init_iters=args.additive_init_iters,
                      region_reg=args.region_reg, region_margin_mm=args.region_margin_mm,
                      print_every=args.print_every)
    cfg = replace(cfg, **parse_sets(args.set, Cfg))
    block = subjects.cohort_block(args)
    args.ids = list(block["subjects"])
    hold = holdout_lib.Holdout(args.holdout_every)
    config = (f"k{cfg.num_gaussians}_{args.render}_{'psf' if cfg.use_psf else 'nopsf'}_ho-{hold.spec}"
              f"{'_splat' if args.trainer == 'splat' else ''}{'_randinit' if args.init == 'random' else ''}")
    config = args.config_name or config
    run_dir = Path(args.out_root) / config / (args.run_name or time.strftime("%y.%m.%d-%H.%M.%S"))
    run_dir.mkdir(parents=True, exist_ok=True)
    files.write_json(dict(args=vars(args), train_config=asdict(cfg), baseline=args.baseline,
                          hardware=hardware.record(device)), run_dir / "config.json")
    files.write_json(block, run_dir / subjects.MANIFEST)
    print(f"{args.baseline} run {run_dir}: {len(args.ids)} subjects, {cfg.num_gaussians} Gaussians, {args.render}, PSF "
          f"{'on' if cfg.use_psf else 'off'}, {args.steps} steps, hold-out {hold.spec} ({hold.describe()})",
          flush=True)
    extractors = make_extractors(args, device) or None
    for i, sid in enumerate(args.ids):
        if (cohort.done_step(run_dir / sid) or -1) >= args.steps:
            print(f"subject {sid}: finished, skipped")
            continue
        fit_subject(args, cfg, run_dir, sid, i, extractors, device)
        summary = cohort.aggregate(run_dir, args.ids, args, f"{args.baseline} cohort: {config}/{run_dir.name}")
        print(f"cohort: {cohort.describe(summary)}", flush=True)
    print(f"done: {run_dir}")


if __name__ == "__main__":
    main()
