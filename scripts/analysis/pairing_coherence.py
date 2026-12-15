"""What the denoiser has to undo, under independent and under Hungarian noise pairing -- a property of the training
pairs alone (no network). For test subjects and several noise draws, the training pair of every Gaussian (eps, z1) is
built as the trainer builds it (couple_noise, cost isotropic in mm) and its displacement d = z1 - eps (the velocity
target; late in sampling the remaining error z1 - z_t = (1 - t) d points the same way) is analysed in mm:

  length       |d| per Gaussian (the path length)
  unpredictable part
               u = d - E[d | z1], E over the noise draws (independent: d minus the position's own offset from the
               population mean; Hungarian: minus the expected assignment). Late in sampling a model knows z1 up to
               (1 - t) u, so u is what it still has to work out from z_t.
  coherence    cos(u_i, u_j) of two Gaussians against their distance |mu_i - mu_j|: do neighbours deviate together?
  visibility   for a context radius r: the share of a Gaussian's u that differs from the mean u of its neighbours within
               r, |u_i - mean_{j: |mu_i - mu_j| < r} u_j| / |u_i| -- what a model can detect by comparing a Gaussian
               with its neighbours up to r. A deviation shared with the neighbours (a coherent shift) is invisible at
               that radius.

    python scripts/analysis/pairing_coherence.py --subjects 50 --draws 4 --out runs/final_eval/pairing/coherence.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'eval'))
from gaussgen.generative_prior.cardiac.data_world import WorldGaussianDataset  # noqa: E402
from gaussgen.generative_prior.flow.matching import couple_noise, prior_noise, set_coupling_workers  # noqa: E402

DBINS = np.array([0, 5, 10, 15, 20, 30, 40, 50, 60, 80, 100, 130, 160])     # mm, pair distance for the coherence
RADII = [5, 10, 15, 20, 30, 40, 60, 80, 120]                               # mm, context radius for the visibility


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', default='runs/lrz_ckpt/h2_ot', help='only for the data paths and the normalisation')
    ap.add_argument('--split', default='test')
    ap.add_argument('--subjects', type=int, default=50)
    ap.add_argument('--draws', type=int, default=16)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--out', default='runs/final_eval/pairing/coherence.json')
    ap.add_argument('--example', type=int, default=3, help='subject index whose first draw is saved for the figure')
    a = ap.parse_args()
    set_coupling_workers(a.workers)
    ck = torch.load(Path(a.run) / 'checkpoint.pt', map_location='cpu', weights_only=False, mmap=True)
    from gaussgen.generative_prior.model.config import FRGConfig
    cfg = FRGConfig()
    for k, v in ck['cfg'].items():                                          # as heldout_world.load_run
        setattr(cfg, k, v)
    mean, std = torch.tensor(ck['cfg']['stats_mean']).float(), torch.tensor(ck['cfg']['stats_std']).float()
    ds = WorldGaussianDataset(cfg.world_gaussians, cfg.world_images, a.split, image_size=cfg.image_size, stats=(mean, std))
    L = float(ds.length_scale_mm)
    w = std[:3]
    ids = list(ds.ids)[:a.subjects]
    acc = {c: dict(cos_sum=np.zeros(len(DBINS) - 1), cos_n=np.zeros(len(DBINS) - 1), vis=[], length=[]) for c in ('independent', 'ot_xyz')}
    ex = {}
    for n, sid in enumerate(ids):
        phys = ds._read_params(sid)[:, :10]
        mus = phys[:, :3] * L
        z1 = ((torch.as_tensor(phys, dtype=torch.float32) - mean) / std)[None]
        Z = z1.expand(a.draws, -1, -1).contiguous()
        g = torch.Generator().manual_seed(int(sid))
        E = prior_noise(None, cfg, like=Z, generator=g)
        D = np.linalg.norm(mus[:, None] - mus[None], axis=-1)
        iu = np.triu_indices(len(mus), 1)
        db = np.digitize(D[iu], DBINS) - 1
        for c in ('independent', 'ot_xyz'):
            P = couple_noise(Z, E, c, w) if c != 'independent' else E
            d = ((Z - P)[..., :3] * std[:3] * L).numpy()                    # displacement start -> Gaussian, mm
            uu = d - d.mean(0, keepdims=True)                                 # its unpredictable part (E over the draws)
            for k in range(a.draws):
                acc[c]['length'].append(float(np.linalg.norm(d[k], axis=1).mean()))
                acc[c].setdefault('ulength', []).append(float(np.linalg.norm(uu[k], axis=1).mean()))
                dk = uu[k]
                nrm = np.linalg.norm(dk, axis=1)
                u = dk / nrm[:, None].clip(1e-9)
                cs = (u @ u.T)[iu]
                ok = (db >= 0) & (db < len(DBINS) - 1)
                acc[c]['cos_sum'] += np.bincount(db[ok], weights=cs[ok], minlength=len(DBINS) - 1)[:len(DBINS) - 1]
                acc[c]['cos_n'] += np.bincount(db[ok], minlength=len(DBINS) - 1)[:len(DBINS) - 1]
                vis = []
                for r in RADII:
                    W = (D < r).astype(np.float32)                            # neighbours within r, the Gaussian itself included
                    nb = (W @ dk) / W.sum(1, keepdims=True)
                    vis.append(float(np.median(np.linalg.norm(dk - nb, axis=1) / nrm.clip(1e-9))))
                acc[c]['vis'].append(vis)
            if n == a.example:
                ex[c] = d[0]; ex[c + '_unpredictable'] = uu[0]
        if n == a.example:
            ex.update(mus=mus, sid=str(sid))
        if (n + 1) % 10 == 0:
            print(n + 1, 'subjects', {c: (round(np.mean(v['length']), 1), [round(x, 2) for x in np.mean(v['vis'], 0)]) for c, v in acc.items()}, flush=True)
    res = dict(split=a.split, subjects=len(ids), draws=a.draws, dbins_mm=DBINS.tolist(), radii_mm=RADII,
               **{c: dict(coherence=(v['cos_sum'] / v['cos_n'].clip(1)).tolist(), pairs=v['cos_n'].tolist(),
                          visibility_median=np.median(v['vis'], 0).tolist(), visibility_q25=np.quantile(v['vis'], 0.25, 0).tolist(),
                          visibility_q75=np.quantile(v['vis'], 0.75, 0).tolist(), length_mm=float(np.mean(v['length'])),
                          unpredictable_mm=float(np.mean(v['ulength'])))
                  for c, v in acc.items()})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res))
    if ex:
        np.savez_compressed(Path(a.out).with_name(f"coherence_example_{ex['sid']}.npz"), **{k: np.asarray(v) for k, v in ex.items()})
    print('wrote', a.out)
    for c in ('independent', 'ot_xyz'):
        print(c, 'length', round(res[c]['length_mm'], 1), 'mm, unpredictable', round(res[c]['unpredictable_mm'], 1), 'mm | coherence', [round(x, 2) for x in res[c]['coherence']],
              '| visibility', [round(x, 2) for x in res[c]['visibility_median']])


if __name__ == '__main__':
    main()
