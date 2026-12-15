"""DINOv2 token maps of the real long-axis views (2-, 3-, 4-chamber; frame 0 = ED), in the feature space of the SAX
store (scripts/data/pack_dinov2_semantic.py): the same encoder (facebook/dinov2-base) and preprocessing (uint8 / 255,
bilinear to 224, replicated to RGB, ImageNet statistics; 16 x 16 patch tokens), projected with the store's PCA
(standardised, whitened, 64 d). Read by h2_pca_render.py for its DINOv2 column. The source data is only read.

    PY=/path/to/env-with-transformers/bin/python        # has transformers; gaussgen does not
    $PY scripts/analysis/dino_lax_tokens.py --subjects <eid>,<eid> --out runs/lrz_ckpt/h2_latest/repr/pca_overlay
    -> <out>/dino_lax_<sid>.npz   {lax_2ch, lax_3ch, lax_4ch: float16 (16, 16, 64)}; token (a, b) is centred on voxel
       ((a + 0.5) H / 16 - 0.5, (b + 0.5) W / 16 - 0.5) of the view, as in the store

--check recomputes the subject's SAX token maps the same way and prints their largest difference from the store.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'data'))
from pack_dinov2_semantic import load_encoder, read, tokens  # noqa: E402

VIEWS = ('2ch', '3ch', '4ch')


def frame0(path):
    v = np.asarray(nib.load(str(path)).dataobj)
    return (v[..., 0] if v.ndim == 4 else v).astype(np.float32) / 255.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--subjects', required=True, help='comma-separated subject ids')
    ap.add_argument('--out', required=True)
    ap.add_argument('--root', default='data/worldspace_preprocess/sa_la_lowmotion')
    ap.add_argument('--store', default='data/worldspace_preprocess/dinov2_sax_f0_pca64_train.lmdb')
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    dev = torch.device('cuda')
    model = load_encoder(dev)
    z = np.load(a.store.replace('.lmdb', '_pca.npz'))
    mu, sd, V = (torch.from_numpy(z[k]).to(dev) for k in ('mu', 'sd', 'V'))
    w = 1.0 / torch.sqrt(torch.from_numpy(z['ev']).to(dev))
    project = lambda img: ((((tokens(model, img, dev) - mu) / sd) @ V) * w).cpu().numpy()      # (S, 16, 16, d)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for sid in a.subjects.split(','):
        res = {}
        for v in VIEWS:
            lax = frame0(Path(a.root) / sid / f'LAX_{v}.nii.gz')[..., 0]                         # (H, W)
            res[f'lax_{v}'] = project(np.ascontiguousarray(lax[None]))[0].astype(np.float16)
            res[f'shape_{v}'] = np.array(lax.shape)
        np.savez(out / f'dino_lax_{sid}.npz', **res)
        msg = f'{sid}: ' + ', '.join(f'{v} {tuple(res[f"shape_{v}"])}' for v in VIEWS)
        if a.check:
            sax = np.ascontiguousarray(np.moveaxis(frame0(Path(a.root) / sid / 'SAX.nii.gz'), 2, 0))   # (S, H, W)
            ref = read(a.store, sid)[0]
            new = project(sax)
            msg += f' | SAX recomputed vs store: largest difference {np.abs(new - ref).max():.3f} (values have unit variance)'
        print(msg, flush=True)


if __name__ == '__main__':
    main()
