"""
In-training validation probe: rendered-volume PSNR against two references.

The metrics the training loop already logs -- `l_fm`, chamfer, per-channel MAE
-- all live in *parameter* space. They answer "did anything move" and, as the
training script's own docstring says, nothing more: a set that renders as a
heart and a blur with the same parameter statistics score alike. This probe
renders the sampled primitives onto the subject's voxel grid and reports two
numbers that should simply rise over training:

    psnr_vs_target   generated vs the subject's own fitted primitives.
                     This is the CEILING -- the best any generative model
                     could do with these targets -- so it isolates the
                     model's error.

    psnr_vs_gt       generated vs the densified volume the primitives were
                     fitted to.  This is what a user would see, and it is
                     bounded by the representation as well as the model.

Both are reported because they fail differently. `psnr_vs_target` rising while
`psnr_vs_gt` stays flat means the model is learning to reproduce a
representation that cannot express the anatomy; the fix is the primitive
budget, not training.

Cost
----
The reference volume and the ceiling render do not change during training, so
they are computed once at construction and cached. Each evaluation then costs
one Euler solve plus one render per subject -- about 1.6 s, against 1.9 s if
the ceiling were recomputed. At 16 subjects per split and two splits that is
roughly a minute, which is why this is worth running periodically rather than
only at the end.

Test is probed alongside validation deliberately. With 16 subjects the estimate
is noisy, and the point is not model selection on test -- it is noticing early
if val and test diverge, which would say the val split is unrepresentative
rather than that the model improved.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ...evaluation.image_metrics import to_unit
from ...evaluation.volume import render_to_grid, volume_scores
from ..flow.matching import euler_sample


class VolumePSNRProbe:
    """Renders samples for a fixed handful of subjects and scores them.

    The subject list is a fixed prefix, not a random draw, so the number is
    comparable across evaluations and across runs -- a resampled subset would
    move for reasons that have nothing to do with the model.
    """

    def __init__(self, ds, dense_root, volume_name: str, seg_name: str,
                 device, n_subjects: int = 16, k_neigh: int = 32,
                 length_scale_mm: float | None = None,
                 rank: int = 0, world: int = 1,
                 image_metrics: bool = False, lax: bool = False,
                 psf: bool = False, keep: int = 0):
        """`image_metrics` adds SSIM and LPIPS next to every PSNR; `lax` scores
        the sample (and caches the target) on the subject's acquired 2ch/3ch/4ch
        planes (cardiac/lax_views.py). Both off by default: a run started without
        them logs exactly what it always did."""
        # Lazy import: the fitting-side `data` package is not present in every
        # deployment. Deferring the import keeps runs that never build a probe
        # from failing at module load.
        from ...gaussian_splatting.data.labels import MYO
        self.ds, self.device, self.k_neigh = ds, device, k_neigh
        # Under DDP each rank takes every world-th subject of the same fixed
        # prefix; the per-subject scores are gathered on rank 0 (`scores`).
        self.idx = list(range(rank, min(n_subjects, len(ds)), world))
        self.ref, self.ceiling, self.myo = {}, {}, {}
        self.image_metrics, self.lax = bool(image_metrics), bool(lax)
        # psf: render through the slice profile (targets fitted with a PSF forward model).
        # keep: condition on `keep` evenly spaced slices (held-out protocol keep-k; 0 = off)
        # and report the 2D metrics separately on the withheld and the conditioning slices.
        self.psf, self.keep, self.split = bool(psf), int(keep), {}
        self.planes, self.lax_ceiling, self.last_lax = {}, {}, None
        if self.lax:
            ph = getattr(ds, 'image_phase', None) or {}
            if ph.get('kind') != 'instant' or not hasattr(ds, '_load_conditioning'):
                print('  lax probe: needs an instant image phase and the LMDB dataset; disabled')
                self.lax = False
        # When the dataset builds a Subject itself (LRZ / LMDB path), use that.
        # Otherwise fall back to the densified NIfTI loader (TUM / frg_dataset).
        use_ds_subject = hasattr(ds, 'subject')
        if not use_ds_subject:
            from ...gaussian_splatting.data.loading import load_subject

        for i in self.idx:
            s = ds[i]
            sid = s['subject']
            if use_ds_subject:
                sub = ds.subject(sid)
                ls = length_scale_mm if length_scale_mm is not None else 60.0
            else:
                sub = load_subject(Path(dense_root) / sid,
                                   volume_name=volume_name, seg_name=seg_name)
                ls = length_scale_mm
                if ls is None:
                    ls = float(np.load(Path(ds.root) / 'subjects' /
                                       f'{sid}.npz')['length_scale_mm'])
            self._subject = sub                      # grid for the next render
            tgt = ds.denormalise(s['z1']).numpy()
            self.ceiling[sid] = render_to_grid(tgt, sub, ls, device,
                                               k_neigh=k_neigh, psf=self.psf)
            if self.keep:
                from ...evaluation.heldout import keep_split
                self.split[sid] = keep_split(int(sub.intensity.shape[2]), self.keep)
            self.ref[sid] = np.asarray(sub.intensity, np.float32)
            self.myo[sid] = sub.label == MYO
            self._geom = getattr(self, '_geom', {})
            self._geom[sid] = (sub, ls)
            if self.lax:
                from .lax_views import LAXPlanes
                e = ds._load_conditioning(sid)
                pl = LAXPlanes(ds.mri_root, sid, e['_frame'], e['n_slices'],
                               tuple(sub.intensity.shape[:2]), int(ds.image_phase['frame']), device)
                if pl.views:
                    self.planes[sid] = pl
                    # The target never changes: score and render it once.
                    self.lax_ceiling[sid] = pl.score(tgt, device, lpips=self.image_metrics)

    def __call__(self, denoiser, cond, cfg, guidance_fn=None) -> dict[str, float]:
        """Sample each probe subject once and average the two PSNRs."""
        return self.reduce([self.scores(denoiser, cond, cfg, guidance_fn)])

    @staticmethod
    def reduce(parts: list[dict]) -> dict[str, float]:
        """Average per-subject score lists, possibly gathered from several ranks."""
        out = {}
        keys = dict.fromkeys(k for p in parts for k in p)       # union, in order
        for k in keys:
            v = [x for p in parts for x in p.get(k, []) if np.isfinite(x)]
            out[k] = float(np.mean(v)) if v else float('nan')
        out['n_subjects'] = sum(len(p['psnr_vs_target']) for p in parts)
        return out

    @torch.no_grad()
    def scores(self, denoiser, cond, cfg, guidance_fn=None,
               progress=None) -> dict[str, list]:
        """Per-subject PSNRs for this rank's share of the probe subjects.
        `progress(done, total)` is called after each subject."""
        was_training = denoiser.training
        denoiser.eval()
        vs_target, vs_gt, vs_gt_myo = [], [], []
        extra = {}                                       # SSIM / LPIPS / LAX lists
        add = lambda k, v: extra.setdefault(k, []).append(v)
        self.last_lax = None
        for i in self.idx:
            s = self.ds[i]
            sid = s['subject']
            z1 = s['z1'][None].to(self.device)
            f = s.get('features')
            sl, geo = s['slices'], s['geometry']
            if self.keep:                                # fixed protocol instead of random views
                e = self.ds._load_conditioning(sid); kept = self.split[sid][0]
                sl, geo = e['slices'][kept], e['geometry'][kept]
                sz = self.ds.image_size
                if tuple(sl.shape[-2:]) != (sz, sz):
                    sl = torch.nn.functional.interpolate(sl, size=(sz, sz), mode='bilinear', align_corners=False)
                    geo = torch.nn.functional.interpolate(geo, size=(sz, sz), mode='bilinear', align_corners=False)
                f = None
            tok = cond(sl[None].to(self.device), geo[None].to(self.device),
                       f[None].to(self.device) if f is not None else None)
            gd = guidance_fn(s) if guidance_fn is not None else None
            z = euler_sample(denoiser, z1.shape, tok, cfg, self.device, guidance=gd)
            gen = self.ds.denormalise(z[0].cpu()).numpy()

            sub, ls = self._geom[sid]
            pred = render_to_grid(gen, sub, ls, self.device, k_neigh=self.k_neigh, psf=self.psf)
            pred_u = to_unit(pred)                       # the metrics take [0, 1]; pred and refs are [-1, 1]
            if self.keep:                                # whole-slice 2D metrics, withheld vs seen
                from ...evaluation.image_metrics import image_metrics as _im
                kept, held = self.split[sid]
                for tag, idx in (('held', held), ('seen', kept)):
                    if not idx:
                        continue
                    ms = [_im(pred_u[..., k], to_unit(self.ref[sid][..., k]), None, device=self.device,
                              lpips=self.image_metrics) for k in idx]
                    for met in ms[0]:
                        add(f'{tag}_{met}2d_vs_gt', float(np.nanmean([m[met] for m in ms])))
            vs_target.append(volume_scores(pred_u, to_unit(self.ceiling[sid]))['psnr'])
            vs_gt.append(volume_scores(pred_u, to_unit(self.ref[sid]))['psnr'])
            vs_gt_myo.append(volume_scores(pred_u, to_unit(self.ref[sid]),
                                           mask=self.myo[sid])['psnr'])
            if self.image_metrics:
                from ...evaluation.image_metrics import volume_metrics
                for ref_name, ref in (('target', self.ceiling[sid]), ('gt', self.ref[sid])):
                    m = volume_metrics(pred_u, to_unit(ref), device=self.device)
                    add(f'psnr2d_vs_{ref_name}', m['psnr2d'])     # psnr_vs_* above is the 3D one
                    add(f'ssim_vs_{ref_name}', m['ssim']); add(f'lpips_vs_{ref_name}', m['lpips'])
            if self.lax and sid in self.planes:
                pl = self.planes[sid]
                res, renders = pl.score(gen, self.device, lpips=self.image_metrics)
                ceil_res, ceil_renders = self.lax_ceiling[sid]
                for met in ('psnr', 'ssim') + (('lpips',) if self.image_metrics else ()):
                    add(f'lax_{met}_vs_gt', float(np.nanmean([r[met] for r in res.values()])))
                    add(f'lax_ceiling_{met}_vs_gt', float(np.nanmean([r[met] for r in ceil_res.values()])))
                if self.last_lax is None:                # first subject: keep a figure panel
                    self.last_lax = {'sid': sid, 'panel': {v: {
                        'acquired': pl.acquired(v), 'target': ceil_renders[v],
                        'generated': renders[v], 'mask': pl.views[v]['mask'],
                        'scores': {'target': ceil_res[v], 'generated': res[v]}} for v in renders}}
            if progress is not None:
                progress(len(vs_target), len(self.idx))
        if was_training:
            denoiser.train()
        return {'psnr_vs_target': vs_target, 'psnr_vs_gt': vs_gt,
                'psnr_vs_gt_myo': vs_gt_myo, **extra}
