"""Data of the appendix figure 'where three query Gaussians look' (paper_charts.attention_queries): for one validation
subject (the --subject-th of the split; no id is stored) and three query Gaussians -- the Gaussian nearest to the
centroid of the LV myocardium, of the LV blood pool and of the RV blood pool, as in h2_qualitative.query_panels -- the
head-mean self-attention of the query over the Gaussian tokens in every layer, renormalised over the Gaussian tokens
(the attention on registers and image tokens is left out). The model sees the subject's own Gaussians at --t (1: clean).

    python scripts/analysis/paper_attention_queries.py --run runs/lrz_ckpt/h2
    -> assets/results/representations/attention_queries_h2.npz
       {run, step, t, mus_mm (G, 3), label (G,), queries (Q,), layers (L,), attn (Q, L, G)}
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'eval'))
from h2_representations import run_subject  # noqa: E402
from heldout_world import guidance_fn, load_run  # noqa: E402

from gaussgen.generative_prior.cardiac import slice_render as sr  # noqa: E402
from gaussgen.generative_prior.cardiac.data_world import WorldGaussianDataset  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', default='runs/lrz_ckpt/h2')
    ap.add_argument('--split', default='val')
    ap.add_argument('--subject', type=int, default=0, help='index in the validation split')
    ap.add_argument('--t', type=float, default=1.0)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    dev = torch.device('cuda')
    run = load_run(Path(a.run), dev)
    cfg = run['cfg']
    ds = WorldGaussianDataset(cfg.world_gaussians, cfg.world_images, a.split, image_size=cfg.image_size, stats=run['stats'])
    sr.set_layout('chol', ds.length_scale_mm, ds.min_scale_mm, ds.max_scale_mm, additive=ds.additive)
    sr.set_psf(bool(getattr(cfg, 'render_psf', False)), 8.0, ds.length_scale_mm)
    sr.set_render_method(getattr(cfg, 'render_method', ds.render_method))
    G = cfg.n_gaussians // cfg.patch_size
    r = run_subject(run, ds, list(ds.ids)[a.subject], dev, guidance_fn(run, dev), [a.t], True, 8, np.random.default_rng(0))
    lab, mus = r['label'], r['mus_mm']
    qs = []
    for c in (2, 1, 3):                                  # LV myocardium, LV blood pool, RV blood pool
        idx = np.flatnonzero(lab == c)
        if len(idx):                                     # the Gaussian nearest to the class's centroid
            qs.append(int(idx[np.argmin(np.linalg.norm(mus[idx] - mus[idx].mean(0), axis=1))]))
    layers = sorted(r['attn'][a.t])
    attn = np.zeros((len(qs), len(layers), G), np.float32)
    for i, q in enumerate(qs):
        for j, l in enumerate(layers):
            w = r['attn'][a.t][l][q, :G].float().numpy()
            attn[i, j] = w / w.sum()
    out = Path(a.out or f'assets/results/representations/attention_queries_{run["name"]}.npz')
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, run=run['name'], step=int(run['step']), t=a.t, mus_mm=np.asarray(mus, np.float32),
                        label=np.asarray(lab, np.int8), queries=np.asarray(qs), layers=np.asarray(layers), attn=attn)
    print('wrote', out, f'({run["name"]}@{run["step"]}, t = {a.t}, {G} Gaussians, queries in classes {[int(lab[q]) for q in qs]})')
    for i, q in enumerate(qs):
        D = np.linalg.norm(mus - mus[q], axis=1)
        row = []
        for l in (2, 6, 8, 10, 12):
            w = attn[i, layers.index(l)]
            o = np.argsort(-w); k = int(np.searchsorted(np.cumsum(w[o]), 0.5)) + 1
            row.append(f'layer {l}: 50% on {k}, median {np.median(D[o[:k]]):.0f} mm')
        print(' ', ' | '.join(row))


if __name__ == '__main__':
    main()
