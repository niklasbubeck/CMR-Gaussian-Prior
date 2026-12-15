"""DINOv2 semantic features of the world-space SAX stacks (ablation e1): one LMDB of per-slice token maps.

For every subject in --root (sa_la_lowmotion): the SAX slices at --frame (0 = ED, the frame the Gaussians are fit
to) through facebook/dinov2-base, the conditioner's own preprocessing (uint8 / 255, bilinear to 224, replicated to
RGB, ImageNet statistics), 16 x 16 patch tokens of 768 d per slice -> standardised PCA -> whitened -> --dims (64; take the first d for fewer).

    PY=/path/to/env-with-transformers/bin/python        # has transformers; gaussgen does not
    $PY scripts/data/pack_dinov2_semantic.py fit-pca             # PCA from --pca-subjects random training subjects
    $PY scripts/data/pack_dinov2_semantic.py extract             # all subjects -> LMDB (resumable)

Store (<out>.lmdb, next to it <out>_pca.npz):
  <eid>        float16 (S, 16, 16, d)  whitened PCA coordinates; axis 1 runs along voxel i, axis 2 along voxel j
  __index__    {'subjects': {eid: {'S', 'H', 'W'}}, 'd', 'grid', 'frame', 'token_centre', 'pca', ...}

Token (a, b) is centred on voxel (i, j) = ((a + 0.5) H / 16 - 0.5, (b + 0.5) W / 16 - 0.5) of its slice. A Gaussian
gets its features by `lookup`: world mm -> voxel through the SAX affine (stored in every gaussians.npz), then
trilinear in (slice, token row, token column), nearest edge value outside. Nothing here depends on K, so the one
store serves the K = 1024 / 2048 / 4096 datasets. The source data is only read.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import lmdb
import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
GRID, D_ENC = 16, 768


def lookup(feat: np.ndarray, H: int, W: int, affine: np.ndarray, mus: np.ndarray) -> np.ndarray:
    """Features (N, d) at world points mus (N, 3): world -> SAX voxel (i, j, k) -> token coordinates -> trilinear."""
    S, d = feat.shape[0], feat.shape[-1]
    vox = (np.linalg.inv(affine) @ np.c_[mus, np.ones(len(mus))].T).T[:, :3]
    u = (vox[:, 0] + 0.5) * GRID / H - 0.5                 # token row (along i)
    v = (vox[:, 1] + 0.5) * GRID / W - 0.5                 # token column (along j)
    k = vox[:, 2]
    g = np.stack([2 * v / (GRID - 1) - 1, 2 * u / (GRID - 1) - 1, 2 * k / max(S - 1, 1) - 1], -1)
    vol = torch.from_numpy(np.ascontiguousarray(feat, np.float32)).permute(3, 0, 1, 2)[None]  # (1, d, S, 16, 16)
    out = F.grid_sample(vol, torch.from_numpy(g).float().view(1, 1, 1, -1, 3), mode='bilinear',
                        padding_mode='border', align_corners=True)
    return out.view(d, -1).T.numpy()


def read(store: str | Path, sid: str):
    """(feat (S, 16, 16, d) float32, H, W) of one subject."""
    env = lmdb.open(str(store), readonly=True, lock=False, subdir=False, readahead=False)
    with env.begin() as t:
        ix = json.loads(t.get(b'__index__'))
        m = ix['subjects'][sid]
        feat = np.frombuffer(t.get(sid.encode()), np.float16).reshape(m['S'], GRID, GRID, ix['d'])
    env.close()
    return feat.astype(np.float32), m['H'], m['W']


# ----------------------------------------------------------------- inputs --
class Slices(torch.utils.data.Dataset):
    def __init__(self, root: Path, sids, frame: int):
        self.root, self.sids, self.frame = root, list(sids), frame

    def __len__(self):
        return len(self.sids)

    def __getitem__(self, i):
        sid = self.sids[i]
        try:
            im = nib.load(self.root / sid / 'SAX.nii.gz')
            v = np.asarray(im.dataobj[..., self.frame] if im.ndim == 4 else im.dataobj, np.float32) / 255.0
            return {'sid': sid, 'ok': True, 'img': np.ascontiguousarray(np.moveaxis(v, 2, 0))}  # (S, H, W)
        except Exception as e:                                          # noqa: BLE001
            return {'sid': sid, 'ok': False, 'why': f'{type(e).__name__}: {str(e)[:120]}'}


def loader(root, sids, frame, workers):
    return torch.utils.data.DataLoader(Slices(root, sids, frame), batch_size=None, shuffle=False,
                                       collate_fn=lambda x: x, num_workers=workers,
                                       prefetch_factor=4 if workers else None)


def load_encoder(dev):
    from transformers import AutoModel
    return AutoModel.from_pretrained('facebook/dinov2-base').to(dev).eval()


@torch.no_grad()
def tokens(model, img: np.ndarray, dev) -> torch.Tensor:
    """(S, H, W) in [0, 1] -> (S, 16, 16, 768) float32."""
    x = torch.from_numpy(img).to(dev)[:, None]
    x = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
    mean = torch.tensor(IMAGENET_MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=dev).view(1, 3, 1, 1)
    x = (x.repeat(1, 3, 1, 1) - mean) / std
    with torch.autocast('cuda', torch.bfloat16):
        out = model(pixel_values=x).last_hidden_state[:, 1:]          # drop CLS; row-major 16 x 16
    return out.float().reshape(-1, GRID, GRID, D_ENC)


def all_sids(root: Path):
    return sorted(d.name for d in root.iterdir() if (d / 'SAX.nii.gz').exists())


# ------------------------------------------------------------------ modes --
def fit_pca(a):
    dev = torch.device('cuda')
    model = load_encoder(dev)
    ids = all_sids(a.root)
    if a.pca_split != 'all':                   # fit on training subjects only: val / test never shape the basis
        pool = set((a.root / f'{a.pca_split}_subjects.txt').read_text().split())
        ids = [i for i in ids if i in pool]
    rng = np.random.default_rng(a.seed)
    sids = sorted(ids[i] for i in rng.choice(len(ids), min(a.pca_subjects, len(ids)), replace=False))
    s1 = torch.zeros(D_ENC, dtype=torch.float64, device=dev)
    s2 = torch.zeros(D_ENC, D_ENC, dtype=torch.float64, device=dev)
    n, used, t0 = 0, [], time.time()
    for it in loader(a.root, sids, a.frame, a.workers):
        if not it['ok']:
            continue
        X = tokens(model, it['img'], dev).reshape(-1, D_ENC).double()
        s1 += X.sum(0); s2 += X.T @ X; n += len(X); used.append(it['sid'])
        if len(used) % 200 == 0:
            print(f'  pca: {len(used)}/{len(sids)} subjects, {n} tokens, {time.time() - t0:.0f} s', flush=True)
    mu = s1 / n
    cov = s2 / n - torch.outer(mu, mu)
    sd = torch.sqrt(torch.clamp(torch.diagonal(cov), min=1e-12))
    ev, V = torch.linalg.eigh(cov / torch.outer(sd, sd))               # standardised PCA
    ev, V = ev.flip(0), V.flip(1)
    evr = (ev / ev.sum()).cpu().numpy()
    d = a.dims
    np.savez(a.pca, mu=mu.float().cpu().numpy(), sd=sd.float().cpu().numpy(), V=V[:, :d].float().cpu().numpy(),
             ev=ev[:d].float().cpu().numpy(), evr=evr[:64], subjects=np.array(used), n_tokens=n, seed=a.seed,
             split=a.pca_split,
             frame=a.frame, encoder='facebook/dinov2-base')
    print(f'PCA from {len(used)} subjects / {n} tokens -> {a.pca}')
    print('  explained variance: ' + '  '.join(f'd={k}: {evr[:k].sum():.3f}' for k in (3, 8, 16, 32, 64)))


def extract(a):
    dev = torch.device('cuda')
    model = load_encoder(dev)
    z = np.load(a.pca)
    mu, sd, V = (torch.from_numpy(z[k]).to(dev) for k in ('mu', 'sd', 'V'))
    w = 1.0 / torch.sqrt(torch.from_numpy(z['ev']).to(dev))
    d = V.shape[1]
    sids = all_sids(a.root)
    if a.limit:
        sids = sids[:a.limit]
    env = lmdb.open(str(a.out), map_size=a.map_gb << 30, subdir=False, readahead=False)
    with env.begin() as t:
        old = t.get(b'__index__')
    index = json.loads(old)['subjects'] if old else {}
    todo = [s for s in sids if s not in index]
    print(f'{a.out}: {len(index)} done, {len(todo)} to do, d = {d}', flush=True)
    meta = {'d': d, 'grid': GRID, 'frame': a.frame, 'encoder': 'facebook/dinov2-base', 'pca': str(a.pca),
            'source': str(a.root), 'layout': f'float16 (S, {GRID}, {GRID}, d); axis 1 along voxel i, axis 2 along j',
            'token_centre': 'voxel (i, j) = ((a + 0.5) H / 16 - 0.5, (b + 0.5) W / 16 - 0.5)',
            'preprocessing': 'uint8 / 255, bilinear 224, RGB replicate, ImageNet mean/std; '
                             'standardised PCA, whitened (unit variance per component)'}
    skipped, t0, done = {}, time.time(), 0
    txn = env.begin(write=True)
    for it in loader(a.root, todo, a.frame, a.workers):
        if not it['ok']:
            skipped[it['sid']] = it['why']; continue
        f = (((tokens(model, it['img'], dev) - mu) / sd) @ V) * w      # (S, 16, 16, d)
        txn.put(it['sid'].encode(), f.half().cpu().numpy().tobytes())
        S, H, W = it['img'].shape
        index[it['sid']] = {'S': S, 'H': H, 'W': W}
        done += 1
        if done % 500 == 0:
            txn.put(b'__index__', json.dumps({'subjects': index, **meta}).encode())
            txn.commit(); txn = env.begin(write=True)
            el = time.time() - t0
            print(f'  {done}/{len(todo)}  {el / done:.3f} s/subject  eta {(len(todo) - done) * el / done / 60:.0f} min',
                  flush=True)
    txn.put(b'__index__', json.dumps({'subjects': index, **meta}).encode())
    txn.commit(); env.sync(); env.close()
    print(f'wrote {done} subjects ({len(index)} in store) in {(time.time() - t0) / 60:.1f} min; '
          f'skipped {len(skipped)}' + (f': {dict(list(skipped.items())[:5])}' if skipped else ''))


if __name__ == '__main__':
    os.environ.setdefault('HF_HUB_OFFLINE', '1')                       # dinov2-base is in the local HF cache
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('mode', choices=('fit-pca', 'extract'))
    p.add_argument('--root', default='data/worldspace_preprocess/sa_la_lowmotion')
    p.add_argument('--out', default='data/worldspace_preprocess/dinov2_sax_f0_pca64_train.lmdb')
    p.add_argument('--pca', default=None, help='default: <out without .lmdb>_pca.npz')
    p.add_argument('--dims', type=int, default=64)
    p.add_argument('--frame', type=int, default=0)
    p.add_argument('--pca-subjects', type=int, default=1000)
    p.add_argument('--pca-split', default='train',
                   help="draw the PCA subjects from <root>/<split>_subjects.txt ('all': every subject in --root)")
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--map-gb', type=int, default=20)
    a = p.parse_args()
    a.root, a.out = Path(a.root), Path(a.out)
    a.pca = Path(a.pca) if a.pca else a.out.with_name(a.out.name.removesuffix('.lmdb') + '_pca.npz')
    {'fit-pca': fit_pca, 'extract': extract}[a.mode](a)
