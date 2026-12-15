"""Guided samples of the prior, scored exactly like the post-hoc fits (posthoc_fit.py): the single-subject Gaussian
fitter is initialised with a sample drawn WITH photometric guidance and its evaluation at step 0 is the score of that
sample -- the fitter's evaluator, renderer, subjects, hold-out and metrics, so the numbers are directly comparable
with the curves of the baselines and of the post-hoc fit (<subject>/log_eval.csv, the row of step 0).

Guidance as in guidance_sweep_clean.py (`sample`): --sample-steps Euler steps; from t = 0.8 on, every sampling step is
followed by --inner gradient steps of size --lam on the conditioning-slice loss at the clean estimate
('inner<K>_late'). --inner 0 is the unguided sample with the same sampler. Total gradient steps on the observed
slices: --inner x (the sampling steps with t >= 0.8), i.e. 20 x --inner at 100 sampling steps.

--conditioning takes the subject's slices away from the network, so that they enter through the guidance steps only
(the model as a prior with an explicit likelihood term, as in diffusion posterior sampling):
    full   the model as trained: image tokens of the given slices and the gradient input channels (default)
    grad   no image tokens; the gradient input channels are kept
    none   no image tokens and zeros in the gradient input channels: the network sees nothing of the subject
The model was trained with cfg_dropout = 0, i.e. never without its conditioning: 'grad' and 'none' run it outside its
training distribution. With them guidance usually wants --schedule const (on along the whole path).

All arguments after -- go to the fitter unchanged (as posthoc_fit.py); --steps 1 is enough, only step 0 is used:

    python scripts/eval/posthoc_guided.py --run runs/lrz_ckpt/h2 --inner 50 -- --data-dir data/worldspace_preprocess/sa_la_lowmotion \
        --split val --n-subjects 100 --num-gaussians 1024 --steps 1 --trainer splat --render pou --set aniso_reg=0.1 \
        --set max_aniso=8.0 --holdout stride2 --eval-every 1 --first-eval-step 1 --metrics psnr,ssim,lpips \
        --video-subjects 0 --wandb disabled --out-root runs/presentation_eval/posthoc_guided/inner50 --config-name compr_12 \
        --run-name val_ho-stride2 --baseline h2_guided_inner50
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from guidance_sweep_clean import SCHEDULES, sample  # noqa: E402
from heldout_world import guidance_fn, load_run  # noqa: E402

from gaussgen.gaussian_splatting_chol.implemented import fit, train_splat  # noqa: E402
from gaussgen.gaussian_splatting_chol.implemented import train as train_knn  # noqa: E402
from gaussgen.generative_prior.cardiac import slice_render as sr  # noqa: E402
from gaussgen.generative_prior.cardiac.data_world import WorldGaussianDataset  # noqa: E402


class NoGradientInput:
    """A run's guidance object for sampling WITHOUT the gradient input channels (the denoiser fills them with zeros);
    renderer and normaliser stay, so the guidance steps still see the given slices."""

    def __init__(self, gd):
        self.cfg, self.renderer, self.normaliser = gd.cfg, gd.renderer, gd.normaliser

    def predict(self, denoiser, z, t, image_tokens):
        return denoiser(z, t, image_tokens, None), None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', required=True, help='the prior: a training run folder or checkpoint')
    ap.add_argument('--sample-steps', type=int, default=100)
    ap.add_argument('--sample-seed', type=int, default=0)
    ap.add_argument('--inner', type=int, default=0, help='gradient steps per guided sampling step (0: no guidance)')
    ap.add_argument('--lam', type=float, default=2.0, help='size of a guidance step (normalised units)')
    ap.add_argument('--schedule', default='late80', choices=sorted(SCHEDULES), help='when guidance is on (late80: t >= 0.8)')
    ap.add_argument('--conditioning', default='full', choices=('full', 'grad', 'none'),
                    help="what the network gets of the given slices (none: nothing, they enter through guidance only)")
    ap.add_argument('--render-method', default=None, choices=('knn', 'splat'),
                    help="forward model of the gradient channels and of guidance (default: the dataset's, i.e. the one the model "
                         "was trained with; 'splat': every Gaussian, as the fitter's evaluator)")
    a, rest = ap.parse_known_args()
    rest = [r for r in rest if r != '--']
    fa = fit.build_parser().parse_args(rest)
    dev = torch.device('cuda')
    run = load_run(Path(a.run), dev)
    cfg = run['cfg']
    cfg.lambda_pg = 0.0
    ds = WorldGaussianDataset(cfg.world_gaussians, cfg.world_images, fa.split, image_size=cfg.image_size, stats=run['stats'])
    sr.set_layout('chol', ds.length_scale_mm, ds.min_scale_mm, ds.max_scale_mm, additive=ds.additive)
    sr.set_psf(bool(getattr(cfg, 'render_psf', False)), 8.0, ds.length_scale_mm)
    sr.set_render_method(a.render_method or getattr(cfg, 'render_method', ds.render_method))
    gfn = guidance_fn(run, dev)
    current = {}

    def initialise(gs, tcfg, img_tensor, affine, region):
        """The prior's guided sample for the subject being fitted, conditioned on the slices of `region` (the kept ones)."""
        sid = current['sid']
        kept = [k for k in range(region.shape[-1]) if bool(region[..., k].any())]
        e = ds.conditioning(sid)
        ki = torch.as_tensor(kept)
        sl, geo, reg = ds._resize(e['slices'][ki], e['geometry'][ki], e['region'][ki])
        gd = gfn({'slices': sl, 'geometry': geo, 'region': reg, 'mask': torch.ones(len(ki), dtype=torch.bool)})
        t0 = time.time()
        with torch.no_grad():
            with torch.autocast('cuda', torch.bfloat16):
                tok = run['cond'](sl[None].to(dev), geo[None].to(dev), None) if a.conditioning == 'full' else None
            p = sample(run, cfg, NoGradientInput(gd) if a.conditioning == 'none' else gd, tok, dev, a.sample_seed,
                       a.lam if a.inner else 0.0, SCHEDULES[a.schedule], a.sample_steps,
                       kind=f'inner{a.inner}' if a.inner else 'plain')
        p = torch.as_tensor(p[:, :10], dtype=torch.float32, device=gs.mus.device)
        if len(p) != gs.mus.shape[0]:
            raise SystemExit(f'the prior generates {len(p)} Gaussians, the fitter was asked for {gs.mus.shape[0]}')
        with torch.no_grad():
            gs.mus.copy_(p[:, :3] * ds.length_scale_mm)
            gs.L_diag.copy_(p[:, 3:6]); gs.L_offdiag.copy_(p[:, 6:9]); gs.raw_intensities.copy_(p[:, 9:10])
        print(f'  initialised from the prior ({Path(a.run).name}@{run["step"]}, {a.sample_steps} steps, {len(kept)} slices; '
              f'conditioning {a.conditioning}; guidance {a.schedule} inner {a.inner} x {a.lam:g}: {time.time() - t0:.1f} s)', flush=True)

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
