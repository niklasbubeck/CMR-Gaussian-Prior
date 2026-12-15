"""Subject-level ViTa features in ViTa's native setting, for the downstream comparison: the subject's own MedMAE file
(processed_seg_allax.npz: SAX and 3 LAX views, 50 frames, 128 x 128), preprocessed exactly as autoMED's ViTA dataset
(3 LAX + the first 6 SAX slices, frames round(0.5 i) for i < 25, min-max over the tensor), through the frozen MAE
encoder (updated_pretrain_mae_allax.pth). Saved per subject: the CLS token, the mean over all tokens, and the mean over
the SAX tokens of the first temporal block (ED). Runs in the autoMED environment.

    /path/to/env-with-transformers/bin/python scripts/analysis/vita_subject_features.py --splits splits.csv --out feats_vita.npz
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vita_at_gaussians import load_model  # noqa: E402

MEDMAE = Path('/path/to/vita/data')
FRAMES = [round(i * 0.5) for i in range(25)]


def native_input(sid):
    z = np.load(MEDMAE / sid / 'processed_seg_allax.npz', allow_pickle=True, mmap_mode='r')
    sax, lax = np.asarray(z['sax'], np.float32), np.asarray(z['lax'], np.float32)
    if sax.shape[0] == 128 and sax.shape[1] == 128:
        sax = sax.transpose(2, 3, 0, 1)
    if lax.shape[0] == 128 and lax.shape[1] == 128:
        lax = lax.transpose(2, 3, 0, 1)
    sax = sax[:6]
    if lax.shape != (3, 50, 128, 128) or sax.shape != (6, 50, 128, 128):
        return None
    x = np.concatenate([lax, sax])[:, FRAMES]
    return (x - x.min()) / max(x.max() - x.min(), 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--splits', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    dev = torch.device('cuda')
    model = load_model(dev)
    sp = pd.read_csv(a.splits, dtype=str)
    cls, mean_all, mean_sax_ed, ok = [], [], [], []
    t0 = time.time()
    with torch.no_grad():
        for n, sid in enumerate(sp.eid):
            x = native_input(sid)
            if x is None:
                cls.append(np.full(1025, np.nan)); mean_all.append(np.full(1025, np.nan)); mean_sax_ed.append(np.full(1025, np.nan))
                ok.append(False)
                continue
            lat, _, _ = model.encoder_imaging(torch.from_numpy(x)[None].to(dev))
            lat = lat[0].float()
            tok = lat[1:].view(9, 5, 16, 16, -1)
            cls.append(lat[0].cpu().numpy()); mean_all.append(lat[1:].mean(0).cpu().numpy())
            mean_sax_ed.append(tok[3:, 0].reshape(-1, tok.shape[-1]).mean(0).cpu().numpy()); ok.append(True)
            if n % 200 == 0:
                print(f'  {n + 1}/{len(sp)} {time.time() - t0:.0f} s', flush=True)
    np.savez(a.out, eid=sp.eid.to_numpy(), ok=np.array(ok), vita_cls=np.stack(cls), vita_mean=np.stack(mean_all),
             vita_mean_sax_ed=np.stack(mean_sax_ed))
    print('wrote', a.out, 'ok', int(np.sum(ok)), 'of', len(ok))


if __name__ == '__main__':
    main()
