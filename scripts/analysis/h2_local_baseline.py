"""Model-free controls for h2_representations.py: how far do position and the local neighbourhood of a Gaussian go?

The same kNN read-outs as h2_representations.py (cosine distance after per-feature standardisation; k = 20 for the
Gaussians, k = 10 for the subjects; the first --train-subjects training subjects as the reference set, the first
--val-subjects val subjects scored, --per-subject random Gaussians each), on hand-built features of the target
Gaussians instead of the model's tokens:

  per Gaussian (tissue class at the centre, balanced accuracy):
    position            the centre (3)
    own parameters      the 10 normalised parameters
    + neighbours k      own parameters + mean and std of the parameters of the k nearest Gaussians + their mean offset
  per subject (volumes from the ED segmentation, R^2):
    parameter mean, std
    intensity x distance histogram   counts of Gaussians per intensity tercile x distance-from-the-centroid bin,
                                     plus the spread of the brightest third's centres
    mean of local features (k = 16)  the subject average of the per-Gaussian '+ neighbours 16' features

    python scripts/analysis/h2_local_baseline.py --run runs/lrz_ckpt/h2_latest --out runs/lrz_ckpt/h2_latest/repr
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from sklearn.metrics import balanced_accuracy_score, r2_score
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from h2_representations import VOLS, seg_info  # noqa: E402

from gaussgen.generative_prior.cardiac.data_world import WorldGaussianDataset  # noqa: E402

KS = (8, 16, 32)


def subject(ds, sid, mean, std, rng, per_subject, vita_dir=None):
    full = ds._read_params(sid)
    phys, dino = full[:, :10], full[:, 10:]                         # DINOv2 PCA features at each centre (if any)
    mus = phys[:, :3] * ds.length_scale_mm
    lab, vols, _ = seg_info(ds, sid, mus)
    z = (phys - mean) / std
    tree = cKDTree(mus)
    feats = {'position': mus, 'own parameters': z}
    for k in KS:
        _, nn = tree.query(mus, k + 1)
        nb = z[nn[:, 1:]]                                                  # (N, k, 10), without the Gaussian itself
        off = (mus[nn[:, 1:]] - mus[:, None]).mean(1)
        feats[f'+ neighbours {k}'] = np.concatenate([z, nb.mean(1), nb.std(1), off], 1)
    if dino.shape[1]:
        feats['DINOv2 at the centre (16)'] = dino[:, :16]
        feats['DINOv2 at the centre (64)'] = dino
        feats['own parameters + DINOv2 (64)'] = np.concatenate([z, dino], 1)
    vita = None
    if vita_dir is not None and (Path(vita_dir) / f'{sid}.npy').exists():
        vita = np.load(Path(vita_dir) / f'{sid}.npy').astype(np.float32)          # (N, 1025), scripts/analysis/vita_at_gaussians.py
        feats['ViTa at the centre (1025)'] = vita
        feats['own parameters + ViTa'] = np.concatenate([z, vita], 1)
    pick = rng.choice(len(z), min(per_subject, len(z)), replace=False)
    # subject descriptors
    inten = z[:, 9]
    c = mus.mean(0); d = np.linalg.norm(mus - c, axis=1)
    tq = np.quantile(inten, [1 / 3, 2 / 3])
    ib = np.digitize(inten, tq)
    db = np.digitize(d, [20, 35, 50, 65, 80])
    hist = np.zeros((3, 6)); np.add.at(hist, (ib, db), 1)
    bright = mus[ib == 2]
    subj = {'parameter mean, std': np.r_[z.mean(0), z.std(0)],
            'intensity x distance histogram': np.r_[hist.ravel() / len(z), bright.std(0), np.ptp(bright, 0)],
            'mean of local features (k = 16)': feats['+ neighbours 16'].mean(0)}
    if dino.shape[1]:
        subj['DINOv2 mean (64)'] = dino.mean(0)
        subj['DINOv2 mean, std (64)'] = np.r_[dino.mean(0), dino.std(0)]
    if vita is not None:
        subj['ViTa mean (1025)'] = vita.mean(0)
    return {'label': lab[pick], 'vols': vols, 'g': {k: v[pick] for k, v in feats.items()}, 's': subj}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--train-subjects', type=int, default=400)
    ap.add_argument('--val-subjects', type=int, default=100)
    ap.add_argument('--per-subject', type=int, default=200)
    ap.add_argument('--vita-dir', default=None, help='per-subject ViTa features at the centres (vita_at_gaussians.py)')
    ap.add_argument('--dino-lmdb', default='data/worldspace_preprocess/dinov2_sax_f0_pca64_train.lmdb',
                    help='the DINOv2 PCA features at the Gaussian centres (e1\'s semantic channels)')
    a = ap.parse_args()
    ck = torch.load(Path(a.run) / 'checkpoint.pt', map_location='cpu', weights_only=False, mmap=True)
    cfg = ck['cfg']
    mean, std = np.array(cfg['stats_mean'])[:10], np.array(cfg['stats_std'])[:10]
    mk = lambda split: WorldGaussianDataset(cfg['world_gaussians'], cfg['world_images'], split,  # noqa: E731
                                            image_size=cfg['image_size'], semantic_lmdb=a.dino_lmdb, semantic_dims=64)
    tr_ds, va_ds = mk('train'), mk('val')
    rng = np.random.default_rng(0)
    tr = [subject(tr_ds, s, mean, std, rng, a.per_subject, a.vita_dir) for s in tr_ds.ids[:a.train_subjects]]
    va = [subject(va_ds, s, mean, std, rng, a.per_subject, a.vita_dir) for s in va_ds.ids[:a.val_subjects]]
    common = set.intersection(*[set(r['g']) for r in tr + va])            # features every subject has
    for r in tr + va:
        r['g'] = {k: v for k, v in r['g'].items() if k in common}
    common_s = set.intersection(*[set(r['s']) for r in tr + va])
    for r in tr + va:
        r['s'] = {k: v for k, v in r['s'].items() if k in common_s}
    knn_c = lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(20, metric='cosine', weights='distance'))  # noqa: E731
    knn_r = lambda: make_pipeline(StandardScaler(), KNeighborsRegressor(10, metric='cosine', weights='distance'))  # noqa: E731
    res = {'gauss_label': {}, 'subject': {}}
    ytr = np.concatenate([r['label'] for r in tr]); yva = np.concatenate([r['label'] for r in va])
    for name in tr[0]['g']:
        Xtr = np.concatenate([r['g'][name] for r in tr]); Xva = np.concatenate([r['g'][name] for r in va])
        res['gauss_label'][name] = float(balanced_accuracy_score(yva, knn_c().fit(Xtr, ytr).predict(Xva)))
    vtr = np.stack([r['vols'] for r in tr]); vva = np.stack([r['vols'] for r in va])
    for name in tr[0]['s']:
        Str = np.stack([r['s'][name] for r in tr]); Sva = np.stack([r['s'][name] for r in va])
        pv = knn_r().fit(Str, vtr).predict(Sva)
        res['subject'][name] = [float(r2_score(vva[:, j], pv[:, j])) for j in range(3)]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / 'local_baseline.json').write_text(json.dumps(res, indent=1))
    pr = json.loads((out / 'probes.json').read_text()) if (out / 'probes.json').exists() else {}
    lines = ['| per Gaussian | tissue (bal. acc.) |', '|---|---|']
    lines += [f'| {k} | {v:.3f} |' for k, v in res['gauss_label'].items()]
    for t in ('1.0', '0.9'):
        if t in pr:
            lines.append(f"| h2 layer 8 tokens, t = {t} | {pr[t]['gauss_label']['layer 8']:.3f} |")
    lines += ['', '| per subject | ' + ' | '.join(VOLS) + ' |', '|---|---|---|---|']
    lines += [f'| {k} | ' + ' | '.join(f'{x:.3f}' for x in v) + ' |' for k, v in res['subject'].items()]
    for t in ('1.0', '0.9', '0.5'):
        if t in pr:
            lines.append(f'| h2 layer 8 tokens, t = {t} | ' + ' | '.join(f'{x:.3f}' for x in pr[t]['subject']['layer 8']) + ' |')
    (out / 'local_baseline.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
