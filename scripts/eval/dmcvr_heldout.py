"""DMCVR on the shared held-out-slice evaluation (cardiac_eval, as scripts/eval/heldout_world.py scores the prior):
the given SAX slices of a stack are encoded, every withheld slice is generated between its two nearest given slices
at its fractional position, and the result is scored on the withheld slices and on the long-axis views.

Inputs as the model was trained (gaussgen/dmcvr/README.md): the 111 px slices are padded to 128 px (the acquired
pixel size is kept) and rescaled so that the LV blood pool of the given slices is 0.5 (SAX_seg.nii.gz, end-diastole);
outputs are mapped back to the dataset's [0, 1] scale and cropped. A withheld slice beyond the given range is its
nearest given slice (as for linear interpolation).

Long-axis views: DMCVR produces SAX slices only. The stack is densified to --la-step slices per slice spacing between
the given slices, and every long-axis pixel is read from this volume by trilinear interpolation at its world position
(a point sample, not a render through the long-axis slice profile).

    python scripts/eval/dmcvr_heldout.py --holdout stride2 --out runs/presentation_eval/grid_baselines/dmcvr/val_ho-stride2
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from cardiac_eval import cohort, files
from cardiac_eval import metrics as ce
from cardiac_eval.evaluation import add_eval_args, make_extractors
from cardiac_eval.holdout import Holdout, interpolation_weights
from cardiac_eval.sax import parse_la_views
from gaussgen.dmcvr import load_dmcvr
from gaussgen.dmcvr.interpolate import between, encode_stack
from gaussgen.gaussian_splatting.data.labels import LV
from gaussgen.generative_prior.cardiac.data_world import WorldGaussianDataset
from gaussgen.generative_prior.cardiac.probe_world import WorldSubject

SIZE = 128


def lv_mean(image_root: Path, sid: str, stack01: torch.Tensor, kept) -> float:
    """Mean intensity of the LV blood pool on the given slices (end-diastole), in the dataset's [0, 1] scale."""
    seg = np.asanyarray(nib.load(str(Path(image_root) / sid / 'SAX_seg.nii.gz')).dataobj)[..., 0]     # (X, Y, S)
    m = torch.as_tensor(np.ascontiguousarray(seg.transpose(2, 0, 1)) == LV, device=stack01.device)[list(kept)]
    v = stack01[list(kept)][m]
    return float(v.mean()) if len(v) > 50 else 0.5


def to_model_size(x: torch.Tensor, fit: str = 'pad'):
    """Slices (N, X, Y) in [0, 1] at the model's 128 x 128 pixels, and the inverse map for its outputs: 'pad' adds a
    black border (the acquired pixel size is kept), 'resize' interpolates bilinearly."""
    X, Y = x.shape[-2:]
    if fit == 'resize':
        f = lambda t, size: torch.nn.functional.interpolate(t[:, None], size=size, mode='bilinear', align_corners=False)[:, 0]
        return f(x, (SIZE, SIZE)), lambda o: f(o, (X, Y))
    px, py = SIZE - X, SIZE - Y
    return (torch.nn.functional.pad(x, (py // 2, py - py // 2, px // 2, px - px // 2), value=0.0),
            lambda o: o[:, px // 2:px // 2 + X, py // 2:py // 2 + Y])


class Volume:
    """The render callback of a slice stack: given slices as acquired, withheld slices as generated, long-axis planes
    by trilinear interpolation of the dense volume `fine` (at slice positions `ks`)."""

    def __init__(self, ws, pred: dict, fine: torch.Tensor, ks: torch.Tensor):
        self.ws, self.pred, self.fine, self.ks = ws, pred, fine, ks
        A = np.eye(4); A[:3] = np.asarray(ws.sax.planes(0)[0]['A'].cpu(), np.float64)
        self.inv = torch.as_tensor(np.linalg.inv(A)[:3], dtype=torch.float32, device=fine.device)

    def __call__(self, plane, frames):
        mask = plane['mask'].to(self.fine.device)         # the evaluation expects renders that are black outside the region
        if plane['kind'] == 'sax':
            k = plane['index']
            return (self.pred[k][None] if k in self.pred else self.ws.sax.image(0, k, frames)) * mask
        X, Y = int(plane['X']), int(plane['Y'])
        dev = self.fine.device
        ij = torch.stack(torch.meshgrid(torch.arange(X, device=dev), torch.arange(Y, device=dev), indexing='ij'), -1).float().reshape(-1, 2)
        A = plane['A'].to(dev).float()
        p = ij @ A[:, :2].T + A[:, 3]                                         # world mm of every pixel of the view
        q = p @ self.inv[:, :3].T + self.inv[:, 3]                            # SAX pixel (i, j) and slice index k
        kf = torch.searchsorted(self.ks, q[:, 2].contiguous().clamp(self.ks[0], self.ks[-1]), right=True).clamp(1, len(self.ks) - 1)
        k0, k1 = self.ks[kf - 1], self.ks[kf]
        w = ((q[:, 2].clamp(self.ks[0], self.ks[-1]) - k0) / (k1 - k0)).clamp(0, 1)
        z = (kf - 1).float() + w                                              # position in the fine stack
        n, H, W = self.fine.shape
        grid = torch.stack([2 * q[:, 1] / (W - 1) - 1, 2 * q[:, 0] / (H - 1) - 1, 2 * z / (n - 1) - 1], -1)
        v = torch.nn.functional.grid_sample(self.fine[None, None], grid[None, None, None], mode='bilinear', padding_mode='zeros',
                                            align_corners=True)
        return v.reshape(1, X, Y) * mask


def dmcvr_volume(model, ds, ws, sid, ddim_steps: int = 20, la_step: int = 4, intensity: str = 'lv', fit: str = 'pad', noise_start: bool = False):
    """(render callback, seconds for the withheld slices, LV mean) of DMCVR for subject `ws` given its kept slices."""
    dev = ws.device
    S = ws.sax.n_slices(0)
    stack = torch.stack([ws.sax.image(0, k, [0])[0] for k in range(S)])                  # (S, X, Y) in [0, 1]
    kept = sorted(ws.kept)
    lv = lv_mean(ds.image_root, sid, stack, kept) if intensity == 'lv' else 0.5
    X, Y = stack.shape[-2:]
    px, py = SIZE - X, SIZE - Y
    x, crop = to_model_size((stack[kept] / (2 * lv)).clamp(0, 1), fit)
    x = x * 2 - 1
    back = lambda o: (crop((o + 1) / 2) * (2 * lv)).clamp(0, 1)
    pos = {k: j for j, k in enumerate(kept)}
    torch.cuda.synchronize(); t0 = time.time()
    codes = None if noise_start else encode_stack(model, x, ddim_steps)
    tg, copies = [], {}
    for h in ws.held:
        ka, kb, w = interpolation_weights(h, kept)
        if ka == kb:
            copies[h] = stack[ka]
        else:
            tg.append((h, pos[ka], pos[kb], float(w)))
    if noise_start:        # the state the sampler starts from, without any step: standard Gaussian noise read out like a sample (channel mean)
        g = torch.Generator(device=dev).manual_seed(0)
        between_ = lambda targets: torch.randn(len(targets), 3, SIZE, SIZE, generator=g, device=dev).mean(1).clamp(-1, 1)
    else:
        between_ = lambda targets: between(model, codes, targets, ddim_steps)
    gen = back(between_([t[1:] for t in tg])) if tg else []
    torch.cuda.synchronize(); seconds = time.time() - t0
    pred = {**copies, **{t[0]: g for t, g in zip(tg, gen)}}
    # the dense volume for the long-axis views: given slices, and la_step - 1 generated positions per slice spacing
    ks, items = [], []
    for ka, kb in zip(kept[:-1], kept[1:]):
        n = (kb - ka) * la_step
        for j in range(n):
            ks.append(ka + j * (kb - ka) / n); items.append((pos[ka], pos[kb], j / n))
    ks.append(float(kept[-1])); items.append((pos[kept[-1]], pos[kept[-1]], 0.0))
    todo = [(j, it) for j, it in enumerate(items) if it[2] > 0]
    g2 = back(between_([it for _, it in todo]))
    fine = torch.zeros(len(items), X, Y, device=dev)
    for j, it in enumerate(items):
        if it[2] == 0:
            fine[j] = stack[kept[it[0]]]
    for (j, _), g in zip(todo, g2):
        fine[j] = g
    return Volume(ws, pred, fine, torch.tensor(ks, device=dev, dtype=torch.float32)), seconds, lv


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--holdout', default='stride2')
    ap.add_argument('--split', default='val')
    ap.add_argument('--subjects', type=int, default=100)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--ddim-steps', type=int, default=20)
    ap.add_argument('--la-step', type=int, default=4, help='generated positions per slice spacing for the long-axis views')
    ap.add_argument('--la-views', default='2ch,3ch,4ch')
    ap.add_argument('--intensity', default='lv', choices=('lv', 'dataset'), help="'lv': LV blood pool = 0.5 (as trained)")
    ap.add_argument('--fit', default='pad', choices=('pad', 'resize'), help="how 111 px slices become 128 px ('pad' keeps the pixel size)")
    ap.add_argument('--run', default='runs/lrz_ckpt/h2', help='only to open the dataset of the prior')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--aggregate', action='store_true')
    ap.add_argument('--noise-start', action='store_true', help='score the noise the sampler starts from instead of a sample (0 steps)')
    add_eval_args(ap)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device('cuda')
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from heldout_world import load_run
    run = load_run(Path(a.run), dev)
    cfg = run['cfg']
    ds = WorldGaussianDataset(cfg.world_gaussians, cfg.world_images, a.split, image_size=cfg.image_size, stats=run['stats'])
    del run
    torch.cuda.empty_cache()
    hold = Holdout(a.holdout)
    picked = [s for s in ds.ids if hold.held(ds.conditioning(s)['n_slices'])][:a.subjects]
    if a.aggregate:
        agg = argparse.Namespace(metrics=a.metrics, steps=0, kid_subsets=a.kid_subsets, kid_subset_size=a.kid_subset_size, seed=a.seed)
        cohort.aggregate(out, [s for s in picked if (out / s / 'DONE').exists()], agg, f'dmcvr: {out.name}')
        return
    want = [m.strip() for m in a.metrics.split(',') if m.strip()]
    extractors = make_extractors(a, dev) or None
    lp = ce.LPIPS(dev) if 'lpips' in want else None
    model = load_dmcvr(device=dev)
    files.write_json(dict(args=vars(a), model=model.info, subjects=len(picked), holdout=hold.value), out / 'config.json')
    for i, sid in enumerate(picked[a.start:], a.start):
        sd = out / sid
        if cohort.done_step(sd) == 0:
            continue
        ws = WorldSubject(ds, sid, dev, hold.value, want, parse_la_views(a.la_views), lp, extractors, fid_batch=a.fid_batch,
                          kid_subsets=a.kid_subsets, kid_subset_size=a.kid_subset_size, seed=a.seed)
        rend, seconds, lv = dmcvr_volume(model, ds, ws, sid, a.ddim_steps, a.la_step, a.intensity, a.fit, a.noise_start)
        sd.mkdir(parents=True, exist_ok=True)
        (sd / 'log_eval.csv').unlink(missing_ok=True)
        row = dict(step=0, **ws.evaluate(rend), train_seconds=seconds, lv_mean=lv)
        files.CSVLog(sd / 'log_eval.csv').write(row)
        if ws.ev.extractors:
            files.atomic_save(cohort.feature_record(ws.ev), sd / cohort.FEATURES)
        cohort.mark_done(sd, 0, seconds)
        print(f'[{i + 1}/{len(picked)}] {sid}  {seconds:.1f} s  ' + '  '.join(f'{k} {row[k]:.2f}' for k in
              ('psnr_holdout', 'psnr_holdout_linear', 'ssim_holdout', 'lpips_holdout', 'psnr_la') if k in row), flush=True)
        del ws


if __name__ == '__main__':
    main()
