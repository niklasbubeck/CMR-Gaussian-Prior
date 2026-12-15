"""Evaluation of the prior on the world-space data (WorldGaussianDataset) with the repository's conventions
(cardiac_eval): the in-training probe (WorldProbe) and the pieces the post-hoc evaluation shares with it
(scripts/eval/heldout_world.py).

Protocol (one subject, WorldSubject): a hold-out split of the SAX stack (cardiac_eval.holdout.Holdout; default
every2: every other slice is held out, so every held-out slice has acquired neighbours and a ground truth) -- the
prior is conditioned on the kept slices, one sample is drawn (fixed seed), and the sample is rendered by the fitters'
own forward model (gaussian_splatting_chol.implemented.render: partition of unity over the 32 nearest Gaussians,
each plane through its own slice-profile PSF) at every plane cardiac_eval.evaluation.Evaluator asks for:

  psnr, ssim[, lpips]             the kept (conditioning) slices           (was seen_psnr)
  *_holdout                       the held-out slices (was held_psnr); val psnr_holdout selects best.pt
  *_holdout_linear                linear interpolation between the kept neighbours (the no-model reference)
  *_la, psnr_la_<view>            the long-axis views of the data, when loaded
  target_<metric>                 the same metrics of the subject's target fit (the ceiling: it saw every slice)
  psnr_vs_target                  the sample against the target fit's render on the held-out slices (pooled over
                                  their region pixels)

Conventions: intensities in [0, 1], PSNR over the sampling region only, SSIM / LPIPS on whole images black outside
it (cardiac_eval.metrics). FID / KID are cohort metrics: the post-hoc evaluation pools them, the probe does not
compute them.

WorldProbe has the interface of probe.VolumePSNRProbe: `scores` returns per-subject lists for this rank's share,
`reduce` averages lists gathered from all ranks. With media_dir, `scores` also writes the labelled montages of the
first subjects (cardiac_eval.images through cardiac_eval.volume: GT | prior | target fit, PSNR burnt in, held-out
slices marked; SAX, long-axis views, planes halfway between slices) and leaves them in `last_media`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from cardiac_eval import metrics as ce
from cardiac_eval import volume
from cardiac_eval.evaluation import Evaluator
from cardiac_eval.holdout import Holdout
from cardiac_eval.sax import SaxSet, parse_la_views

from . import slice_render as sr
from ..flow.matching import euler_sample
from ...gaussian_splatting_chol.implemented.render import GaussianSet, psf_of, renderer

DEFAULT_HOLDOUT = 'every2'          # every other SAX slice held out: each has acquired neighbours and a ground truth
DEFAULT_METRICS = 'psnr,ssim'       # the probe's (cheap) subset of cardiac_eval.evaluation.METRICS


def gaussian_set(params, length_scale_mm: float, device, additive: bool = False) -> GaussianSet:
    """chol-layout parameters (K, >= 10), physical units as the dataset stores them (slice_render.LAYOUT: means in
    world mm / length scale, raw Cholesky entries, raw intensity), as a renderable GaussianSet."""
    p = torch.as_tensor(np.asarray(params)[:, :10], dtype=torch.float32, device=device)
    return GaussianSet.from_cholesky(p[:, :3] * length_scale_mm, sr.chol_L(p), torch.nn.functional.softplus(p[:, 9]),
                                     additive, device)


def dataset_forward_model(ds) -> dict:
    """How the dataset's fits render (its config.json): psf (cardiac_eval.psf.PSF or None), additive, method (render.py:
    'splat' for fits trained by slice splatting, builder.trainer 'splat'; else the legacy 'knn' they were fitted
    with) and k (the training neighbours; only for 'knn')."""
    cfg = json.loads((Path(ds.gauss_root) / 'config.json').read_text())
    tc, b = cfg.get('train_config', {}), cfg.get('builder', {})
    return dict(psf=psf_of(tc) if b.get('psf', tc.get('use_psf', True)) else None,
                additive=b.get('render', 'mean') == 'additive', k=int(tc.get('K', 32)),
                method='splat' if b.get('trainer') == 'splat' else 'knn')


@torch.no_grad()
def sample_prior(denoiser, cond, cfg, ds, e: dict, kept: list[int], device, guidance_fn=None,
                 seed: int = 0, stats=None, trajectory: list | None = None) -> np.ndarray:
    """One sample of the prior conditioned on the slices `kept` of the subject's stack e (ds.conditioning): the
    generated Gaussians (K, C) in the dataset's physical units (de-standardised with stats = (mean, std), default
    the dataset's). Fixed seed: the same noise at every evaluation. trajectory: a list that receives every Euler
    state (normalised, CPU; euler_sample's trajectory), for the centre paths of cardiac/trajectories.py."""
    ki = torch.as_tensor(kept)
    sl, geo, reg = ds._resize(e['slices'][ki], e['geometry'][ki], e['region'][ki])
    sample = {'slices': sl, 'geometry': geo, 'region': reg, 'mask': torch.ones(len(ki), dtype=torch.bool)}
    gd = guidance_fn(sample) if guidance_fn is not None else None
    g = torch.Generator(device=device).manual_seed(int(seed))
    with torch.autocast('cuda', torch.bfloat16, enabled=torch.device(device).type == 'cuda'):
        tok = cond(sl[None].to(device), geo[None].to(device), None)
        z = euler_sample(denoiser, (1, cfg.n_gaussians, cfg.c_gaussian), tok, cfg, device, guidance=gd, generator=g,
                         trajectory=trajectory, n_frames=cfg.n_sampling_steps if trajectory is not None else 0)
    z = z[0].float().cpu()
    return (z * stats[1] + stats[0] if stats is not None else ds.denormalise(z)).numpy()


class WorldSubject:
    """One subject of a WorldGaussianDataset set up for the shared evaluation: its stack as a cardiac_eval SaxSet
    (the same SAX.nii.gz / SAX_region.nii.gz the dataset reads, + the long-axis views la_views), the hold-out split
    and an Evaluator for the metrics `want`; render callbacks for generated parameters and for the target fit."""

    def __init__(self, ds, sid: str, device, holdout=DEFAULT_HOLDOUT, want=('psnr', 'ssim'), la_views=(),
                 lpips_net=None, extractors=None, **evaluator_kw):
        if int(ds.frame) != 0:
            raise ValueError('the shared evaluation loads end-diastole (frame 0); the dataset was fitted at frame '
                             f'{ds.frame}')
        self.ds, self.sid, self.device = ds, sid, torch.device(device)
        self.sax = SaxSet(ds.image_root, [sid], 'ed', str(device), 1, la_views=tuple(la_views))
        self.hold = Holdout(holdout)
        S = self.sax.n_slices(0)
        self.kept, self.held = self.hold.kept(S), self.hold.held(S)
        self.ev = Evaluator(self.sax, self.hold.value, list(want), device, incep=extractors, lpips_net=lpips_net,
                            **evaluator_kw)
        self.fm = dataset_forward_model(ds)
        self._target = None

    def render_of(self, params):
        """The render callback (cardiac_eval: render(plane, frames)) of chol-layout parameters, by the dataset's
        forward model (dataset_forward_model: every Gaussian splatted onto each plane, or the k nearest)."""
        gs = gaussian_set(params, self.ds.length_scale_mm, self.device, self.fm['additive'])
        return renderer(gs, psf=self.fm['psf'], method=self.fm['method'], k=self.fm['k'])

    @property
    def has_target(self) -> bool:
        return getattr(self.ds, 'has_fit', lambda s: True)(self.sid)

    def target(self):
        """The render callback of the subject's target fit (cached: each plane is rendered once); None for a subject
        without a fit (an evaluation split scored on its images only)."""
        if self._target is None and self.has_target:
            self._target = self.render_of(self.ds._read_params(self.sid))
        return self._target

    def evaluate(self, render) -> dict:
        """The subject's metrics (Evaluator row means; FID / KID features are left in self.ev.features)."""
        return self.ev(render, distances=False)[0]

    def psnr_vs_target(self, render) -> float:
        """`render` against the target fit's render, pooled over the region pixels of the held-out slices (of all
        slices without a hold-out)."""
        fitted, held = self.ev.split_planes(0)
        sse = n = 0.0
        for p in (held or fitted):
            m = p['mask'].to(self.device)
            a, b = ce.squared_error(render(p, [0]), self.target()(p, [0]), m)
            sse, n = sse + a, n + b
        return ce.psnr_from_mse(sse / n) if n else float('nan')

    def montages(self, renders: list, stem: Path, title: str = '') -> dict:
        """Labelled montages <stem>.png, _la.png, _interp.png of [(label, render), ...] (cardiac_eval.volume)."""
        return volume.evaluate_subject(self.sax, 0, renders, self.device, Path(stem), video=True, held=self.held,
                                       title=title)['files']


class WorldProbe:

    def __init__(self, ds, device, n_subjects: int = 16, holdout=DEFAULT_HOLDOUT, rank: int = 0, world: int = 1,
                 metrics: str = DEFAULT_METRICS, la_views='2ch,3ch,4ch', seed: int = 0):
        self.ds, self.device, self.seed = ds, device, int(seed)
        self.hold = Holdout(holdout)
        want = [m.strip() for m in str(metrics).split(',') if m.strip()]
        if set(want) & {'fid', 'kid'}:
            raise ValueError('the probe does not compute FID / KID (cohort metrics: scripts/eval/heldout_world.py)')
        lpips_net = ce.LPIPS(torch.device(device)) if 'lpips' in want else None
        picked = []                                   # the first n_subjects with held-out slices (lazily: a large
        for s in ds.ids:                              # training split is not read in full)
            if len(picked) >= n_subjects:
                break
            if not self.hold or self.hold.held(ds.conditioning(s)['n_slices']):
                picked.append(s)
        self.idx = picked[rank::world]
        self.subjects, self.ref = {}, {}
        self.last_media = []
        for sid in self.idx:
            ws = WorldSubject(ds, sid, device, self.hold.value, want, parse_la_views(la_views), lpips_net)
            self.subjects[sid] = ws
            self.ref[sid] = ({f'target_{k}': v for k, v in ws.evaluate(ws.target()).items()
                              if '_linear' not in k} if ws.has_target else {})   # the ceiling, computed once

    @staticmethod
    def reduce(parts: list[dict]) -> dict[str, float]:
        out = {}
        for k in dict.fromkeys(k for p in parts for k in p):
            v = [x for p in parts for x in p.get(k, []) if np.isfinite(x)]
            out[k] = float(np.mean(v)) if v else float('nan')
        out['n_subjects'] = sum(len(p.get('psnr', [])) for p in parts)
        return out

    @torch.no_grad()
    def scores(self, denoiser, cond, cfg, guidance_fn=None, progress=None, media_dir=None,
               media_subjects: int = 1) -> dict[str, list]:
        was_training = denoiser.training
        denoiser.eval()
        res: dict[str, list] = {}
        self.last_media = []
        for n, sid in enumerate(self.idx):
            ws = self.subjects[sid]
            gen = sample_prior(denoiser, cond, cfg, self.ds, self.ds.conditioning(sid), ws.kept, self.device,
                               guidance_fn, self.seed)
            rend = ws.render_of(gen)
            row = {**ws.evaluate(rend), **self.ref[sid]}
            if ws.has_target:
                row['psnr_vs_target'] = ws.psnr_vs_target(rend)
            for k, v in row.items():
                res.setdefault(k, []).append(float(v))
            if media_dir is not None and n < media_subjects:
                files = ws.montages([('prior', rend)] + ([('target fit', ws.target())] if ws.has_target else []),
                                    Path(media_dir) / sid,
                                    f'{sid}: prior conditioned on {len(ws.kept)} slices ({self.hold.spec})')
                self.last_media.append((sid, files))
            if progress is not None:
                progress(n + 1, len(self.idx))
        if was_training:
            denoiser.train()
        return res
