"""ViTa (Zhang et al., MAE pretraining on UK Biobank cine, all axes) features at the Gaussian centres of the world-space
data, for the model-free controls of h2_local_baseline.py. Runs in the autoMED environment (the ViTa code lives there).

Input as the ViTa dataset builds it (autoMED src/datasets/npzs.py ViTA): (9, 25, 128, 128) = 3 LAX + 6 SAX slices,
frames round(0.5 i) for i < 25, min-max normalised over the whole tensor. Here: the world-space SAX stack (frame axis
of SAX.nii.gz, uint8) zero-padded centrally to 128 x 128 at its own resolution, the LAX slots zero (as the earlier
ukbb_vita_cine store), and the stack covered by 6-slice windows (starts 0, (S - 6) // 2, S - 6; fewer slices: zero
padding); a slice's features are the mean over the windows that contain it. Tokens: (S, t = 5, 16, 16, 1025); the
first temporal patch (frames 0-4: ED, the phase of the Gaussians) is kept. A Gaussian gets the token features at its
centre: world mm -> SAX voxel -> token grid (token (a, b) centred on padded pixel (8a + 3.5, 8b + 3.5)), trilinear.

    /path/to/env-with-transformers/bin/python scripts/analysis/vita_at_gaussians.py \\
        --subjects /path/to/vita_feats/subjects.json --out /path/to/vita_feats
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

AUTOMED = Path('/path/to/autoMED')
CKPT = ('/path/to/vita/checkpoints/'
        'updated_ckpts/updated_pretrain_mae_allax.pth')
FRAMES = [round(i * 0.5) for i in range(25)]
P = 128


def load_model(dev):
    # autoMED's package __init__ files import unrelated models (TiTok loads a missing file at import): register the
    # parent packages as empty namespaces so that only the ViTa modules are executed. autoMED itself is not changed.
    import types
    sys.path.insert(0, str(AUTOMED))
    for name in ('src', 'src.models', 'src.models.first_stage', 'src.models.first_stage.token'):
        if name not in sys.modules:
            mod = types.ModuleType(name)
            mod.__path__ = [str(AUTOMED / name.replace('.', '/'))]
            sys.modules[name] = mod
    from src.models.first_stage.token.vita.vita import ReconMAE
    m = ReconMAE(img_shape=[9, 25, P, P], patch_size=[5, 8, 8], use_both_axes=True, mask_ratio=0.0, ckpt_path=CKPT)
    return m.to(dev).eval()


def pad128(a):
    """(..., H, W) -> (..., 128, 128), centred zero padding (or centre crop); returns the offsets (i0, j0)."""
    H, W = a.shape[-2:]
    out = np.zeros(a.shape[:-2] + (P, P), a.dtype)
    i0, j0 = (P - H) // 2, (P - W) // 2
    si, sj = max(0, -i0), max(0, -j0)
    di, dj = max(0, i0), max(0, j0)
    h, w = min(H - si, P - di), min(W - sj, P - dj)
    out[..., di:di + h, dj:dj + w] = a[..., si:si + h, sj:sj + w]
    return out, i0, j0


@torch.no_grad()
def slice_tokens(model, sax, dev, lax=None):
    """sax (S, T, H, W) uint8 -> (S, 16, 16, 1025) float32 ED tokens; the padding offsets. lax: optional list of the
    2ch, 3ch, 4ch views (1, T, H, W), padded to 128 the same way and put into ViTa's three LAX slots (else zeros);
    then also returns their (3, 16, 16, 1025) ED tokens (mean over the windows) and padding offsets."""
    S = sax.shape[0]
    lx = np.zeros((3, 25, P, P), np.float32); loff = []
    if lax is not None:
        for v, l in enumerate(lax):
            xl, a0, b0 = pad128(l[:, FRAMES].astype(np.float32))
            lx[v] = xl[0]; loff.append((a0, b0))
    lacc = np.zeros((3, 16, 16, 1025), np.float32)
    x, i0, j0 = pad128(sax[:, FRAMES].astype(np.float32))                   # (S, 25, 128, 128)
    starts = sorted({0, max(0, (S - 6) // 2), max(0, S - 6)})
    acc = np.zeros((S, 16, 16, 1025), np.float32); cnt = np.zeros(S)
    for s0 in starts:
        win = np.zeros((6, 25, P, P), np.float32)
        n = min(6, S - s0); win[:n] = x[s0:s0 + n]
        inp = np.concatenate([lx, win])                                    # 3 LAX (zero unless given) + 6 SAX
        inp = (inp - inp.min()) / max(inp.max() - inp.min(), 1e-6)
        lat, _, _ = model.encoder_imaging(torch.from_numpy(inp)[None].to(dev))
        tok = lat[0, 1:].float().view(9, 5, 16, 16, -1)[3:3 + n, 0]           # SAX slots, first temporal patch
        acc[s0:s0 + n] += tok.cpu().numpy(); cnt[s0:s0 + n] += 1
        lacc += lat[0, 1:].float().view(9, 5, 16, 16, -1)[:3, 0].cpu().numpy()
    if lax is not None:
        return (acc / cnt[:, None, None, None]).astype(np.float32), i0, j0, lacc / len(starts), loff
    return (acc / cnt[:, None, None, None]).astype(np.float32), i0, j0


def lookup(feat, i0, j0, affine, mus):
    S = feat.shape[0]
    vox = (np.linalg.inv(affine) @ np.c_[mus, np.ones(len(mus))].T).T[:, :3]
    u = (vox[:, 0] + i0 - 3.5) / 8.0                                         # token row (along i)
    v = (vox[:, 1] + j0 - 3.5) / 8.0
    g = np.stack([2 * v / 15 - 1, 2 * u / 15 - 1, 2 * vox[:, 2] / max(S - 1, 1) - 1], -1)
    vol = torch.from_numpy(np.ascontiguousarray(feat)).permute(3, 0, 1, 2)[None]   # (1, d, S, 16, 16)
    out = F.grid_sample(vol, torch.from_numpy(g).float().view(1, 1, 1, -1, 3), mode='bilinear',
                        padding_mode='border', align_corners=True)
    return out.view(feat.shape[-1], -1).T.numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subjects', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    S = json.load(open(a.subjects))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device('cuda')
    model = load_model(dev)
    G, I = Path(S['gauss_root']), Path(S['image_root'])
    if not G.is_absolute():
        G, I = Path(__file__).resolve().parents[2] / G, Path(__file__).resolve().parents[2] / I
    for split in ('train', 'val'):
        for n, sid in enumerate(S[split]):
            f = out / f'{sid}.npy'
            if f.exists():
                continue
            im = nib.load(str(I / sid / 'SAX.nii.gz'))
            sax = np.moveaxis(np.asarray(im.dataobj), (2, 3), (0, 1))               # (S, T, H, W)
            z = np.load(G / sid / 'gaussians.npz')
            feat, i0, j0 = slice_tokens(model, sax, dev)
            np.save(f, lookup(feat, i0, j0, z['affine'], z['mus']).astype(np.float16))
            if n % 50 == 0:
                print(f'  {split} {n + 1}/{len(S[split])} {sid} S={sax.shape[0]} H,W={sax.shape[2:]}', flush=True)


if __name__ == '__main__':
    main()
