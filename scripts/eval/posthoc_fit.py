"""Post-hoc fitting from the generative prior: the single-subject Gaussian fitter of the compression study
(gaussgen.gaussian_splatting_chol.implemented.fit: same optimiser, schedule, forward model, evaluation steps, metrics
and log files as the gauss_pou baseline), but initialised with the prior's sample conditioned on the kept slices
instead of the image-based initialisation. Its curves (<subject>/log_eval.csv: PSNR / SSIM / LPIPS on the fitted and
held-out slices and the long-axis views against the step and the fit time; FID / KID features at the end) are
therefore directly comparable with the baselines'. The sampling time is part of the fit time (the initialisation).

All arguments after --run go to the fitter unchanged, e.g. the settings of the gauss_pou baseline at K = 1024:

    python scripts/eval/posthoc_fit.py --run runs/lrz_ckpt/h2 -- --data-dir data/worldspace_preprocess/sa_la_lowmotion \
        --split val --n-subjects 100 --num-gaussians 1024 --steps 10000 --trainer splat --render pou \
        --set aniso_reg=0.1 --set max_aniso=8.0 --holdout stride2 --eval-every 5000 --first-eval-step 1 \
        --video-subjects 0 --wandb disabled --out-root runs/presentation_eval/posthoc --config-name compr_12 \
        --run-name val_ho-stride2 --baseline h2_posthoc
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from heldout_world import guidance_fn, load_run  # noqa: E402

from gaussgen.gaussian_splatting_chol.implemented import fit, train_splat  # noqa: E402
from gaussgen.gaussian_splatting_chol.implemented import train as train_knn  # noqa: E402
from gaussgen.generative_prior.cardiac import slice_render as sr  # noqa: E402
from gaussgen.generative_prior.cardiac.data_world import WorldGaussianDataset  # noqa: E402
from gaussgen.generative_prior.cardiac.probe_world import sample_prior  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', required=True, help='the prior: a training run folder or checkpoint')
    ap.add_argument('--sample-steps', type=int, default=50)
    ap.add_argument('--sample-seed', type=int, default=0)
    a, rest = ap.parse_known_args()
    rest = [r for r in rest if r != '--']
    fa = fit.build_parser().parse_args(rest) if hasattr(fit, 'build_parser') else None
    split = fa.split if fa is not None else rest[rest.index('--split') + 1]
    dev = torch.device('cuda')
    run = load_run(Path(a.run), dev)
    cfg = run['cfg']
    cfg.n_sampling_steps, cfg.lambda_pg = a.sample_steps, 0.0
    ds = WorldGaussianDataset(cfg.world_gaussians, cfg.world_images, split, image_size=cfg.image_size, stats=run['stats'])
    sr.set_layout('chol', ds.length_scale_mm, ds.min_scale_mm, ds.max_scale_mm, additive=ds.additive)
    sr.set_psf(bool(getattr(cfg, 'render_psf', False)), 8.0, ds.length_scale_mm)
    sr.set_render_method(getattr(cfg, 'render_method', ds.render_method))
    gfn = guidance_fn(run, dev)
    current = {}

    def initialise(gs, tcfg, img_tensor, affine, region):
        """The prior's sample for the subject being fitted, conditioned on the slices of `region` (the kept ones)."""
        sid = current['sid']
        kept = [k for k in range(region.shape[-1]) if bool(region[..., k].any())]
        p = sample_prior(run['den'], run['cond'], cfg, ds, ds.conditioning(sid), kept, dev, gfn, a.sample_seed,
                         stats=run['stats'])
        p = torch.as_tensor(p[:, :10], dtype=torch.float32, device=gs.mus.device)
        if len(p) != gs.mus.shape[0]:
            raise SystemExit(f'the prior generates {len(p)} Gaussians, the fitter was asked for {gs.mus.shape[0]}')
        with torch.no_grad():
            gs.mus.copy_(p[:, :3] * ds.length_scale_mm)
            gs.L_diag.copy_(p[:, 3:6]); gs.L_offdiag.copy_(p[:, 6:9]); gs.raw_intensities.copy_(p[:, 9:10])
        print(f'  initialised from the prior ({Path(a.run).name}@{run["step"]}, {a.sample_steps} steps, {len(kept)} slices)',
              flush=True)

    train_splat.initialise = initialise
    train_knn.initialise = initialise
    fit_subject = fit.fit_subject

    def wrapped(args, tcfg, run_dir, sid, position, extractors, device):
        current['sid'] = sid
        return fit_subject(args, tcfg, run_dir, sid, position, extractors, device)

    fit.fit_subject = wrapped
    fit.main(rest)


if __name__ == '__main__':
    main()
