"""Attention statistics of the Gaussian tokens per subject (h2_representations.attention_stats, t = 1) for --subjects
validation subjects: per layer the mean attention distance between Gaussians, the share on the same tissue class and
the share of the slice attention on the nearest given slice, each with its value under uniform attention.

    python scripts/analysis/paper_attention.py --run runs/lrz_ckpt/h2 --subjects 50
    -> assets/results/representations/attention_subjects.json   {run, step, t, subjects, layers: {layer: {key: [per subject]}}}
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'eval'))
from h2_representations import attention_stats, run_subject  # noqa: E402
from heldout_world import guidance_fn, load_run  # noqa: E402

from gaussgen.generative_prior.cardiac import slice_render as sr  # noqa: E402
from gaussgen.generative_prior.cardiac.data_world import WorldGaussianDataset  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', default='runs/lrz_ckpt/h2')
    ap.add_argument('--split', default='val')
    ap.add_argument('--subjects', type=int, default=50)
    ap.add_argument('--t', type=float, default=1.0)
    ap.add_argument('--out', default='assets/results/representations/attention_subjects.json')
    a = ap.parse_args()
    dev = torch.device('cuda')
    run = load_run(Path(a.run), dev)
    cfg = run['cfg']
    ds = WorldGaussianDataset(cfg.world_gaussians, cfg.world_images, a.split, image_size=cfg.image_size, stats=run['stats'])
    sr.set_layout('chol', ds.length_scale_mm, ds.min_scale_mm, ds.max_scale_mm, additive=ds.additive)
    sr.set_psf(bool(getattr(cfg, 'render_psf', False)), 8.0, ds.length_scale_mm)
    sr.set_render_method(getattr(cfg, 'render_method', ds.render_method))
    gfn = guidance_fn(run, dev)
    rng = np.random.default_rng(0)
    G, R = cfg.n_gaussians // cfg.patch_size, cfg.n_registers
    layers = {}
    ids = list(ds.ids)[:a.subjects]
    for n, sid in enumerate(ids):
        r = run_subject(run, ds, sid, dev, gfn, [a.t], True, 8, rng)
        st = attention_stats(r, a.t, G, R)
        for i, d in st.items():
            for k, v in d.items():
                layers.setdefault(str(i), {}).setdefault(k, []).append(float(v))
        del r
        if (n + 1) % 10 == 0:
            print(n + 1, 'subjects', flush=True)
    Path(a.out).write_text(json.dumps(dict(run=run['name'], step=int(run['step']), t=a.t, subjects=len(ids), layers=layers)))
    for i in sorted(layers, key=int):
        print(i, {k: f"{np.mean(v):.3f} +- {np.std(v):.3f}" for k, v in layers[i].items() if k in ('dist', 'same', 'near_slice', 'same_chance', 'near_chance', 'dist_uniform')})


if __name__ == '__main__':
    main()
