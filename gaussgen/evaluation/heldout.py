"""Shared pieces of the held-out-slice evaluation (protocol keep-k, `keep_split`): the evaluation dataset, checkpoint loading
for the trained runs, sampling with the photometric terms, the linear and fit-to-kept-slices baselines, and the
whole-image metrics. Used by the scripts under scripts/eval and scripts/analysis.
"""

from __future__ import annotations

import argparse
import os
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from gaussgen.evaluation.volume import render_to_grid                       # noqa: E402
from gaussgen.gaussian_splatting.model.render import evaluate_knn, scatter_to_volume  # noqa: E402
from gaussgen.gaussian_splatting.data.loading import Subject                 # noqa: E402
from gaussgen.gaussian_splatting.fitting.fitter import FitConfig, StaticFitter  # noqa: E402
from gaussgen.generative_prior.model.config import FRGConfig                 # noqa: E402
from gaussgen.generative_prior.model.dit import FRGDenoiser                  # noqa: E402
from gaussgen.generative_prior.flow.matching import euler_sample             # noqa: E402
from gaussgen.generative_prior.cardiac.conditioning import SliceConditioner  # noqa: E402
from gaussgen.generative_prior.cardiac.data_lmdb import CardiacLMDBDataset   # noqa: E402
from gaussgen.generative_prior.cardiac.slice_render import CardiacGuidance, renderer_from_batch  # noqa: E402
from gaussgen.generative_prior.flow.guidance import ParameterNormaliser      # noqa: E402
from gaussgen import paths

L = str(paths.LMDB_ROOT)
MRI = str(paths.UKBB_ROOT)
LS = 60.0
# Protocol keep-k: condition on k evenly spaced SAX slices, score the withheld rest. Sparse settings, so that a
# subject with 7 or more slices keeps at least one held-out slice at every k, and the k values form a slice-count
# curve for models trained with random slice counts.
KEEP = (2, 4, 6)


def keep_split(n_slices: int, k: int) -> tuple[list[int], list[int]]:
    """Protocol keep-k: k evenly spaced slices (the first and last included) are the input, the rest are withheld."""
    from cardiac_eval.holdout import Holdout              # one implementation: Holdout('keep<k>')
    h = Holdout(f'keep{k}')
    return h.kept(n_slices), h.held(n_slices)

# run -> (checkpoint, encoder, coord). Architecture flags are not all in the
# checkpoint's cfg, so they are stated here.
RUNS = {
    'a': ('runs/a_dinov2_nogeom_v2/checkpoint.pt', 'dinov2', 'none'),
    # The v2 ladder (array 288606), corrected geometry. The old runs and the
    # *_fx reruns are superseded; load_run refuses pre-fix geometry anyway.
    'b': ('runs/b_dinov2_geom_v2/checkpoint.pt', 'dinov2', 'cardiac'),
    'c': ('runs/c_patchify_v2/checkpoint.pt', 'patchify', 'cardiac'),
    'd': ('runs/d_rope_v2/checkpoint.pt', 'patchify', 'cardiac'),
    'h1': ('runs/h1_photometric/checkpoint.pt', 'patchify', 'cardiac'),
    'h2': ('runs/h2_photometric_render/checkpoint.pt', 'patchify', 'cardiac'),
    'e1': ('runs/e1_dinov2_w0375/checkpoint.pt', 'patchify', 'cardiac'),
    'e2': ('runs/e2_dinov2_w01/checkpoint.pt', 'patchify', 'cardiac'),
}


def make_dataset(split, sem_lmdb=None, sem_dims=0):
    """The TUM eval dataset. With `sem_lmdb`, the targets carry the semantic
    channels a semantic run was trained on -- needed only for its channel
    statistics (denormalise, guidance), never for rendering."""
    kw = {}
    if sem_lmdb:
        kw = dict(semantic_lmdb=sem_lmdb, semantic_dims=sem_dims,
                  semantic_stats=f'{paths.DATA_ROOT}/lrz_stats_sem{sem_dims}_{Path(sem_lmdb).stem}.npz')
    return CardiacLMDBDataset(
        lmdb_path=f'{L}/sparse_gauss_bf16.lmdb', phase_frame=0,
        ed_lmdb=f'{L}/ukbb_sax_f0_fp16.lmdb',
        mri_root=MRI, splits_json=str(paths.DATA_ROOT / 'lrz_splits.json'), valid_ids_file=str(paths.DATA_ROOT / 'tum_valid_ids.txt'),
        frames_root=str(paths.FRAMES_ROOT), split=split, n_views=8, image_size=128, seed=0,
        need_geometry=True, max_cache_subjects=4,
        stats_cache=str(paths.DATA_ROOT / 'tum_stats_f0.npz'), **kw)


def load_run(name, dev):
    ck_path, encoder, coord = RUNS[name]
    ck = torch.load(ck_path, map_location='cpu', weights_only=False)
    saved = ck['cfg']
    if (coord != 'none' or saved.get('rope')) and saved.get('geometry') != 'fixed':
        raise SystemExit(f'{ck_path}: trained on the old transposed geometry channels; '
                         f'only the corrected geometry exists now -- evaluate a retrained run')
    cfg = FRGConfig(c_gaussian=int(saved['c_gaussian']),
                    hidden_dim=saved['hidden_dim'], n_blocks=saved['n_blocks'],
                    n_heads=saved['n_heads'], head_dim=saved['head_dim'],
                    n_registers=saved['n_registers'], image_size=saved['image_size'],
                    concat_render_grad=bool(saved.get('concat_render_grad', False)),
                    cfg_scale=1.0, lambda_pg=float(saved.get('lambda_pg', 0.0))
                    if saved.get('concat_render_grad') else 0.0)
    for k in ('prediction', 'patch_size', 'rope', 'rope_dims', 'rope_min_wavelength_mm',
              'rope_max_wavelength_mm', 'rope_length_scale_mm', 'rope_t_scale'):
        if k in saved:
            setattr(cfg, k, saved[k])
    geom = coord == 'cardiac'
    ckw = dict(coord_dim=7 if geom else 0, use_intensity=geom and encoder != 'patchify',
               patch_size=8, patch_dim=768)
    cond = (SliceConditioner.with_dino(cfg, **ckw) if encoder == 'dinov2'
            else SliceConditioner(cfg, encoder=encoder, **ckw))
    den = FRGDenoiser(cfg)
    den.load_state_dict(ck['denoiser']); cond.load_state_dict(ck['cond'])
    sh = ck['ema']['shadow']                       # evaluate the EMA weights
    den.load_state_dict(sh['denoiser'], strict=False)
    cond.load_state_dict(sh['cond'], strict=False)
    sem = saved.get('semantic_lmdb') if int(saved.get('semantic_dims') or 0) else None
    return dict(den=den.to(dev).eval(), cond=cond.to(dev).eval(), cfg=cfg,
                step=int(ck['step']), image_size=int(saved['image_size']), geom=geom,
                sem=(sem, int(saved.get('semantic_dims') or 0)))


def plain_subject(sub, intensity, affine):
    """Same cardiac frame and grid convention, no labels (segmentation-free, as the
    training targets were fit)."""
    return Subject(subject_id=sub.subject_id, intensity=np.ascontiguousarray(intensity, np.float32),
                   label=np.zeros(intensity.shape, np.int64), affine=np.asarray(affine, np.float64),
                   zooms=np.linalg.norm(np.asarray(affine)[:3, :3], axis=0),
                   R=sub.R, origin=sub.origin, report={})


class KeptSubject(Subject):
    """The subject with the held-out slices removed from everything the fitter
    reads: they get label -1 (zero weight, so initialisation never seeds a
    primitive there and copies their intensity), a blank intensity, and are
    left out of the voxel set the loss is computed on."""

    def volume_points(self, length_scale_mm, device='cpu'):
        coords, inten, ijk = super().volume_points(length_scale_mm, device)
        keep = torch.as_tensor(self.label.reshape(-1) >= 0, device=coords.device)
        return coords[keep], inten[keep], ijk[keep]


def fit_kept(sub, kept, dev, iters):
    """Per-subject fit to the kept slices only, rendered on the full grid."""
    aff = np.asarray(sub.affine, np.float64)
    img = np.asarray(sub.intensity, np.float32).copy()
    lab = np.zeros(img.shape, np.int64)
    held = [k for k in range(img.shape[2]) if k not in kept]
    img[..., held] = -1.0
    lab[..., held] = -1
    ks = KeptSubject(subject_id=sub.subject_id, intensity=img, label=lab, affine=aff,
                     zooms=np.linalg.norm(aff[:3, :3], axis=0), R=sub.R, origin=sub.origin,
                     report={})
    cfg = FitConfig(n_primitives=16384, iters=iters, fitter='mcmc', densify=True,
                    knn_cache=True, knn_search_dtype='bfloat16', log_every=10 ** 9)
    fitter = StaticFitter(ks, cfg, device=str(dev))
    assert not np.isin(fitter.ijk[:, 2].cpu().numpy(), held).any()   # no held-out voxel in the loss
    fitter.fit(verbose=False)
    full = plain_subject(sub, sub.intensity, aff)
    coords, _, ijk = full.volume_points(LS, device=dev)
    with torch.no_grad():
        x, Sigma, w, feat = fitter._canonical_state()
        out = [evaluate_knn(coords[s:s + 32768], x, Sigma, w, feat, k_neigh=cfg.k_neigh)[:, 0]
               for s in range(0, coords.shape[0], 32768)]
        vol = scatter_to_volume(torch.cat(out), ijk, full.intensity.shape, fill=-1.0)
    return vol.cpu().numpy().astype(np.float32)


def linear(img, kept, held):
    """(H, W, S) -> interpolated slices at `held` from the nearest kept neighbours (cardiac_eval.holdout.linear)."""
    from cardiac_eval.holdout import linear as _linear
    return _linear(img, kept, held, axis=-1)


_FP32Guidance = CardiacGuidance        # its predict() computes the render gradient in fp32 itself (kept name)


@torch.no_grad()
def sample(run, ds, e, kept, dev):
    """`ds` must carry the run's channel statistics (semantic runs: 12 + dims)."""
    sl = e['slices'][kept]                             # (k, 1, H, W) in [0, 1]
    geo = e['geometry'][kept]
    sz = run['image_size']
    if tuple(sl.shape[-2:]) != (sz, sz):
        sl = F.interpolate(sl, size=(sz, sz), mode='bilinear', align_corners=False)
        geo = F.interpolate(geo, size=(sz, sz), mode='bilinear', align_corners=False)
    guidance = None
    if run['cfg'].concat_render_grad:                  # h1/h2/e/f: grad R_Seen channels + PG
        rend = renderer_from_batch({'geometry': geo[None].to(dev), 'slices': sl[None].to(dev)},
                                   max_points=20000)
        norm = ParameterNormaliser(ds.mean, ds.std).to(dev)
        guidance = _FP32Guidance(run['cfg'], renderer=rend, normaliser=norm, use_cfg=False)
    # bf16 autocast: 5.7x faster than fp32, identical metrics to 0.015 dB
    # (runs/sampling_steps_b_v2, 10 subjects x 6 step counts).
    with torch.autocast('cuda', torch.bfloat16):
        tok = run['cond'](sl[None].to(dev), geo[None].to(dev), None)
        z = euler_sample(run['den'], (1, len(ds._read_params(ds.ids[0])), run['cfg'].c_gaussian), tok, run['cfg'], dev,
                         guidance=guidance)
    return ds.denormalise(z[0].float().cpu()).numpy()[:, :12]


def metrics(pred, ref, roi, device='cpu'):
    """Per held-out slice: PSNR / SSIM / LPIPS over the whole slice and the heart
    ROI, plus the squared error sums so a pooled (3D) PSNR over all of a subject's
    held-out slices can be formed in `summarize`."""
    from gaussgen.evaluation.image_metrics import image_metrics, to_unit
    out = {}
    for name, m in (('full', None), ('heart', roi)):
        mm = image_metrics(to_unit(pred), to_unit(ref), m, device=device)    # sse_*: raw [-1, 1], range 2
        out.update({f'{k}_{name}': v for k, v in mm.items()})
        e = (pred.astype(np.float64) - ref) ** 2
        out[f'sse_{name}'] = float(e.sum() if m is None else e[m].sum())
        out[f'n_{name}'] = int(e.size if m is None else m.sum())
    return out
