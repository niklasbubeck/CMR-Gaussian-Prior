"""Qualitative comparison with the baselines of the compression study (val split), for the presentation: the same
withheld slices and long-axis views rendered by linear interpolation, the per-subject Gaussian fit (gauss_pou), the
per-subject SIREN, the meta-learned initialisation (each as saved at the end of its optimisation on the kept slices)
and our prior's sample, with absolute-error maps and the PSNR of each panel.

  baselines_heldout_<n>.png    one withheld slice (every other slice given): image row and |error| row
  baselines_sparsity_<n>.png   the same withheld slice with every 2nd, 3rd and 4th slice given: image and |error| rows
  baselines_lax_<protocol>_<n>.png   the 2-, 3- and 4-chamber views (image and |error| rows), one figure per protocol,
                                     and ..._<view>.png: one view per figure (landscape)
  existing_methods_<n>.png     the 4-chamber view of the baselines alone (every other slice given)

The figures show UK Biobank images. The baselines' folders are only read.

    python scripts/eval/presentation_qualitative.py --run runs/lrz_ckpt/h2 --out assets/visuals/qualitative
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from heldout_world import guidance_fn, load_run  # noqa: E402

from cardiac_eval import holdout as holdout_lib  # noqa: E402
from cardiac_eval.psf import PSF  # noqa: E402
from cardiac_eval.sax import parse_la_views  # noqa: E402
from gaussgen.gaussian_splatting_chol.implemented.render import GaussianSet, renderer as gauss_renderer  # noqa: E402
from gaussgen.generative_prior.cardiac import slice_render as sr  # noqa: E402
from gaussgen.generative_prior.cardiac.data_world import WorldGaussianDataset  # noqa: E402
from gaussgen.generative_prior.cardiac.probe_world import WorldSubject, sample_prior  # noqa: E402
from implicit_baselines.shared import render as inr_render  # noqa: E402
from implicit_baselines.shared.coords import CoordNorm  # noqa: E402
from implicit_baselines.single_subject import models as inr_models  # noqa: E402

ROOT = Path('/path/to/compression_results')
TUM = '#0065BD'
HOS = ('stride2', 'stride3', 'stride4')
HO_LABEL = {'stride2': 'every 2nd slice given\n(20 mm apart)', 'stride3': 'every 3rd slice given\n(30 mm apart)',
            'stride4': 'every 4th slice given\n(40 mm apart)'}


def inr(path: Path, sax, dev):
    """render(plane, frames) of a single-subject INR checkpoint (SIREN, or the fine-tuned meta-learned initialisation)."""
    ck = torch.load(path, map_location='cpu', weights_only=False)
    net = inr_models.INR(inr_models.ModelConfig(**ck['model_config'])).to(dev)
    net.load_state_dict(ck['model'])
    net.eval()
    return inr_render.renderer(lambda si: net, sax, psf=PSF(**ck['psf']), norm=CoordNorm.from_dict(ck['coords']), device=dev,
                               amp_dtype=None)


def gauss(path: Path, dev):
    z = np.load(path)
    gs = GaussianSet.from_cholesky(z['mus'], z['L'], z['intensities'].reshape(-1), False, dev)
    return gauss_renderer(gs, psf=PSF(), method='splat')


FINAL_BASELINES = Path('runs/final_eval/baselines')      # the learned baselines on the test split (2026-12-09), outside the shared folder


def baselines(sid, ho, sax, dev, C=12, split='val'):
    if split != 'val':
        return {
            'Per-subject\nGaussian fitting': gauss(ROOT / f'single_subject/gauss_pou/compr_{C}/{split}_ho-{ho}/{sid}/gaussians.npz', dev),
            'Per-subject\nSIREN': inr(ROOT / f'single_subject/siren/compr_{C}/{split}_c{C}_ho-{ho}/{sid}/checkpoints/last.pt', sax, dev),
            'Meta-learned\ninitialisation': inr(sorted((FINAL_BASELINES / f'metalearn/compr_{C}').glob(
                f'{split}_ho-{ho}_s*'))[-1] / sid / 'checkpoints/last.pt', sax, dev),
        }
    return {
        'Per-subject\nGaussian fitting': gauss(ROOT / f'single_subject/gauss_pou/compr_{C}/val_ho-{ho}/{sid}/gaussians.npz', dev),
        'Per-subject\nSIREN': inr(ROOT / f'single_subject/siren/compr_{C}/val_c{C}_ho-{ho}/{sid}/checkpoints/last.pt', sax, dev),
        'Meta-learned\ninitialisation': inr(sorted((ROOT / f'metalearn/compr_{C}/10k_c{C}/finetune_single/compr_{C}').glob(
            f'val_ho-{ho}_s*'))[-1] / sid / 'checkpoints/last.pt', sax, dev),
    }


def psnr(a, b, m):
    return float(10 * np.log10(1.0 / max(float(((a - b)[m] ** 2).mean()), 1e-12)))


def show(ax, im, m, cmap='gray', vmax=1.0):
    ax.imshow(np.where(m, im, 0), cmap=cmap, vmin=0, vmax=vmax)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def panel_rows(fig, axs, r0, cols, gt, m, err_max=0.35, row_label=None, titles=True):
    """Image row r0 and |error| row r0 + 1 of the methods `cols` [(label, image or None)]."""
    for c, (lab, im) in enumerate(cols):
        ours = lab.startswith('Ours')
        if im is None:
            axs[r0, c].axis('off'); axs[r0 + 1, c].axis('off'); continue
        show(axs[r0, c], im, m)
        if c == 0:
            axs[r0 + 1, c].axis('off')
        else:
            show(axs[r0 + 1, c], np.abs(im - gt), m, 'magma', err_max)
            axs[r0 + 1, c].set_xlabel(f'{psnr(im, gt, m):.1f} dB', fontsize=12, color=TUM if ours else '#333333',
                                      weight='bold' if ours else 'normal')
        if titles:
            axs[r0, c].set_title(lab, fontsize=11, color=TUM if ours else '#333333', weight='bold' if ours else 'normal')
    if row_label:
        axs[r0, 0].set_ylabel(row_label, fontsize=11); axs[r0 + 1, 1].set_ylabel('|error|', fontsize=10)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--subjects', type=int, default=3, help='the first N val subjects')
    ap.add_argument('--skip', type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': ['Liberation Sans', 'DejaVu Sans'], 'figure.facecolor': 'white'})
    dev = torch.device('cuda')
    run = load_run(Path(a.run), dev)
    cfg = run['cfg']
    cfg.n_sampling_steps, cfg.lambda_pg = 50, 0.0
    ds = WorldGaussianDataset(cfg.world_gaussians, cfg.world_images, 'val', image_size=cfg.image_size, stats=run['stats'])
    sr.set_layout('chol', ds.length_scale_mm, ds.min_scale_mm, ds.max_scale_mm, additive=ds.additive)
    sr.set_psf(bool(getattr(cfg, 'render_psf', False)), 8.0, ds.length_scale_mm)
    sr.set_render_method(getattr(cfg, 'render_method', ds.render_method))
    gfn = guidance_fn(run, dev)
    for n, sid in enumerate(list(ds.ids)[a.skip:a.skip + a.subjects]):
        name = chr(ord('A') + n + a.skip)
        e = ds.conditioning(sid)
        per_ho = {}
        for ho in HOS:
            ws = WorldSubject(ds, sid, dev, ho, ['psnr'], parse_la_views('2ch,3ch,4ch'))
            S = ws.sax.n_slices(0)
            stack = torch.stack([ws.sax.image(0, k, [0]).to(dev) for k in range(S)])
            lin = holdout_lib.linear(stack, ws.kept, ws.held, axis=0)
            rend = baselines(sid, ho, ws.sax, dev)
            rend['Ours\n(no fitting)'] = ws.render_of(sample_prior(run['den'], run['cond'], cfg, ds, e, ws.kept, dev, gfn, 0,
                                                                  stats=run['stats']))
            per_ho[ho] = dict(ws=ws, lin=lin, rend=rend, S=S)
        S = per_ho['stride2']['S']
        common = [k for k in range(1, S - 1) if all(k in per_ho[h]['ws'].held for h in HOS)]
        # the withheld slice shown: the same one for every protocol where one exists, else each protocol's own
        # withheld slice nearest the middle of the stack
        k_of = {h: (min(common, key=lambda x: abs(x - S / 2)) if common
                    else min(per_ho[h]['ws'].held, key=lambda x: abs(x - S / 2))) for h in HOS}

        def sax_cols(ho):
            d = per_ho[ho]; ws = d['ws']
            k = k_of[ho]
            p = ws.sax.planes(0)[k]
            gt = ws.sax.plane_image(p, [0])[0].cpu().numpy(); m = p['mask'].cpu().numpy()
            cols = [('Acquired\n(withheld)', gt), ('Linear\ninterpolation', d['lin'][k][0].cpu().numpy() if k in ws.held else None)]
            cols += [(lab, r(p, [0])[0].cpu().numpy()) for lab, r in d['rend'].items()]
            return cols, gt, m

        # 1. one withheld slice, every other slice given
        cols, gt, m = sax_cols('stride2')
        fig, axs = plt.subplots(2, len(cols), figsize=(2.5 * len(cols), 5.5), squeeze=False)
        panel_rows(fig, axs, 0, cols, gt, m)
        fig.tight_layout(h_pad=0.3, w_pad=0.3)
        fig.savefig(out / f'baselines_heldout_{name}.png', dpi=150); plt.close(fig)
        # 2. the same slice with every 2nd / 3rd / 4th slice given
        fig, axs = plt.subplots(6, len(cols), figsize=(2.5 * len(cols), 15.6), squeeze=False)
        for i, ho in enumerate(HOS):
            cols, gt, m = sax_cols(ho)
            panel_rows(fig, axs, 2 * i, cols, gt, m, row_label=HO_LABEL[ho] + ('' if common else f'\nslice {k_of[ho]}'), titles=i == 0)
        fig.tight_layout(h_pad=0.3, w_pad=0.3)
        fig.savefig(out / f'baselines_sparsity_{name}.png', dpi=130); plt.close(fig)
        # 3. the long-axis views (never given to any method), one figure per protocol: per view an image row and an
        #    |error| row; and the 4-chamber view of the baselines alone (what fitting produces between the slices)
        names = list(per_ho['stride2']['rend'])
        for ho in HOS:
            d = per_ho[ho]
            la = {q['view']: q for q in d['ws'].sax.la_planes(0)}
            views = [v for v in ('2ch', '3ch', '4ch') if v in la]
            if not views:
                continue
            fig, axs = plt.subplots(2 * len(views), len(names) + 1, figsize=(2.75 * (len(names) + 1), 5.5 * len(views)), squeeze=False)
            for i, v in enumerate(views):
                pl = la[v]
                gt = d['ws'].sax.plane_image(pl, [0])[0].cpu().numpy(); m = pl['mask'].cpu().numpy()
                cols = [(f'Acquired {v[0]}-chamber view\n(never given)', gt)] + [(lab, d['rend'][lab](pl, [0])[0].cpu().numpy()) for lab in names]
                panel_rows(fig, axs, 2 * i, cols, gt, m, row_label=f'{v[0]}-chamber', titles=i == 0)
                axs[2 * i, 0].imshow(gt, cmap='gray', vmin=0, vmax=1)                  # the acquired view in full
                f1, a1 = plt.subplots(2, len(cols), figsize=(2.75 * len(cols), 5.6), squeeze=False)      # one view, landscape
                panel_rows(f1, a1, 0, cols, gt, m)
                a1[0, 0].imshow(gt, cmap='gray', vmin=0, vmax=1)
                f1.tight_layout(h_pad=0.3, w_pad=0.3)
                f1.savefig(out / f'baselines_lax_{ho}_{name}_{v}.png', dpi=140); plt.close(f1)
            fig.suptitle(HO_LABEL[ho].replace('\n', ' '), fontsize=13, x=0.01, ha='left')
            fig.tight_layout(h_pad=0.3, w_pad=0.3, rect=(0, 0, 1, 0.985))
            fig.savefig(out / f'baselines_lax_{ho}_{name}.png', dpi=130); plt.close(fig)
        d = per_ho['stride2']
        la = {q['view']: q for q in d['ws'].sax.la_planes(0)}
        if '4ch' in la:
            pl = la['4ch']
            gt = d['ws'].sax.plane_image(pl, [0])[0].cpu().numpy(); m = pl['mask'].cpu().numpy()
            base = [n_ for n_ in names if not n_.startswith('Ours')]
            cols = [('Acquired 4-chamber view\n(never given)', gt)] + [(lab, d['rend'][lab](pl, [0])[0].cpu().numpy()) for lab in base]
            fig, axs = plt.subplots(2, len(cols), figsize=(2.75 * len(cols), 5.6), squeeze=False)
            panel_rows(fig, axs, 0, cols, gt, m)
            axs[0, 0].imshow(gt, cmap='gray', vmin=0, vmax=1)
            fig.tight_layout(h_pad=0.3, w_pad=0.3)
            fig.savefig(out / f'existing_methods_{name}.png', dpi=140); plt.close(fig)
        print('wrote figures of subject', name, f'(slices {k_of} of {S})', flush=True)


if __name__ == '__main__':
    main()
