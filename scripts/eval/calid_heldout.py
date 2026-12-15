"""CaLID on the shared held-out-slice evaluation (cardiac_eval, as scripts/eval/heldout_world.py scores the prior and
scripts/eval/dmcvr_heldout.py scores DMCVR), in three stages because CaLID runs in its own environment:

  --stage export   the given slices of every subject, prepared as CaLID was trained (padded from 111 to 128 px at the
                   acquired pixel size; LV blood pool of the given slices at 0.5), to <out>/inputs/<subject>.npz
  (CaLID env)      python -m gaussgen.calid.scripts.densify_heldout --dir <out>     -> <out>/dense/<subject>.npz:
                   the stack of given slices after 3 bisections (8 intervals between two given slices)
  --stage score    the withheld slices and the long-axis views read from the dense stack and scored

CaLID generates the midpoint between two slices, so a withheld slice at fraction w between its two nearest given
slices is the dense slice at 8 w: exact for every 2nd slice (w = 1/2, one bisection) and every 4th slice
(w = 1/4, 1/2, 3/4, two bisections); for every 3rd slice (w = 1/3, 2/3) it is interpolated linearly between the two
adjacent dense slices. A withheld slice beyond the given range is its nearest given slice (as for linear
interpolation). The long-axis views are read from the dense stack by trilinear interpolation (a point sample, not a
render through the long-axis slice profile).

    python scripts/eval/calid_heldout.py --stage export --holdout stride2 --out runs/presentation_eval/grid_baselines/calid/val_ho-stride2
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dmcvr_heldout import Volume, lv_mean, to_model_size  # noqa: E402

from cardiac_eval import cohort, files  # noqa: E402
from cardiac_eval import metrics as ce  # noqa: E402
from cardiac_eval.evaluation import add_eval_args, make_extractors  # noqa: E402
from cardiac_eval.holdout import Holdout, interpolation_weights  # noqa: E402
from cardiac_eval.sax import parse_la_views  # noqa: E402
from gaussgen.generative_prior.cardiac.data_world import WorldGaussianDataset  # noqa: E402
from gaussgen.generative_prior.cardiac.probe_world import WorldSubject  # noqa: E402

ROUNDS = 3


def calid_volume(ws, out: Path, sid: str):
    """(render callback, seconds for the withheld slices, LV mean) of CaLID for subject `ws` from its dense stack
    <out>/dense/<sid>.npz; None if the stack has not been computed."""
    f = out / 'dense' / f'{sid}.npz'
    if not f.exists():
        return None
    dev = ws.device
    S = ws.sax.n_slices(0)
    stack = torch.stack([ws.sax.image(0, k, [0])[0] for k in range(S)])                      # (S, X, Y) in [0, 1]
    kept = sorted(ws.kept)
    z = np.load(f); meta = np.load(out / 'inputs' / f'{sid}.npz')
    lv = float(meta['lv'])
    q = 2 ** int(z['rounds'])
    crop = to_model_size(stack[:1], str(meta['fit']) if 'fit' in meta else 'pad')[1]
    dense = (crop(torch.as_tensor(z['dense'].astype(np.float32), device=dev)) * (2 * lv)).clamp(0, 1)   # the dataset's scale
    pos = {k: j for j, k in enumerate(kept)}
    pred, rounds_needed = {}, 0
    for h in ws.held:
        ka, kb, w = interpolation_weights(h, kept)
        if ka == kb:
            pred[h] = stack[ka]
            continue
        t = pos[ka] * q + w * q
        lo = int(np.floor(t + 1e-6)); fr = t - lo
        if fr < 1e-6:
            pred[h] = dense[lo]
            level = next(r for r in range(1, int(z['rounds']) + 1) if (lo % (q >> r)) == 0)
        else:
            pred[h] = (1 - fr) * dense[lo] + fr * dense[lo + 1]
            level = int(z['rounds'])
        rounds_needed = max(rounds_needed, level)
    ks = torch.tensor([kept[j // q] + (j % q) * (kept[min(j // q + 1, len(kept) - 1)] - kept[j // q]) / q for j in range(len(dense))],
                      device=dev, dtype=torch.float32)
    for j, k in enumerate(kept):                                              # given slices as acquired
        dense[j * q] = stack[k]
    seconds = float(z['seconds'][max(rounds_needed, 1) - 1])                  # the bisection rounds the withheld slices need
    return Volume(ws, pred, dense, ks), seconds, lv


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', required=True, choices=('export', 'score', 'aggregate'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--holdout', default='stride2')
    ap.add_argument('--split', default='val')
    ap.add_argument('--subjects', type=int, default=100)
    ap.add_argument('--la-views', default='2ch,3ch,4ch')
    ap.add_argument('--intensity', default='lv', choices=('lv', 'dataset'), help="export: 'lv' = LV blood pool at 0.5 (as trained)")
    ap.add_argument('--fit', default='pad', choices=('pad', 'resize'), help="export: how 111 px slices become 128 px")
    ap.add_argument('--run', default='runs/lrz_ckpt/h2', help='only to open the dataset of the prior')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--images', default=None, help='another preprocessed image folder (e.g. another dataset); default: the run\'s')
    ap.add_argument('--ids', default=None, help='comma-separated subject ids instead of the first --subjects of --split')
    add_eval_args(ap)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device('cuda')
    from heldout_world import load_run
    run = load_run(Path(a.run), dev)
    cfg = run['cfg']
    ds = WorldGaussianDataset(cfg.world_gaussians, a.images or cfg.world_images, a.split, image_size=cfg.image_size, stats=run['stats'],
                              require_fits=not a.images)
    del run
    torch.cuda.empty_cache()
    hold = Holdout(a.holdout)
    picked = [s for s in (a.ids.split(',') if a.ids else ds.ids) if hold.held(ds.conditioning(s)['n_slices'])][:a.subjects]
    if a.stage == 'aggregate':
        agg = argparse.Namespace(metrics=a.metrics, steps=0, kid_subsets=a.kid_subsets, kid_subset_size=a.kid_subset_size, seed=a.seed)
        cohort.aggregate(out, [s for s in picked if (out / s / 'DONE').exists()], agg, f'calid: {out.name}')
        return
    score = a.stage == 'score'
    want = [m.strip() for m in a.metrics.split(',') if m.strip()]
    extractors = (make_extractors(a, dev) or None) if score else None
    lp = ce.LPIPS(dev) if score and 'lpips' in want else None
    (out / 'inputs').mkdir(exist_ok=True)
    for i, sid in enumerate(picked):
        sd = out / sid
        if score and cohort.done_step(sd) == 0:
            continue
        ws = WorldSubject(ds, sid, dev, hold.value, want if score else ['psnr'], parse_la_views(a.la_views), lp, extractors,
                          fid_batch=a.fid_batch, kid_subsets=a.kid_subsets, kid_subset_size=a.kid_subset_size, seed=a.seed)
        S = ws.sax.n_slices(0)
        stack = torch.stack([ws.sax.image(0, k, [0])[0] for k in range(S)])                  # (S, X, Y) in [0, 1]
        kept = sorted(ws.kept)
        if not score:
            lv = lv_mean(ds.image_root, sid, stack, kept) if a.intensity == 'lv' else 0.5
            x = to_model_size((stack[kept] / (2 * lv)).clamp(0, 1), a.fit)[0]
            np.savez_compressed(out / 'inputs' / f'{sid}.npz', x=x.cpu().numpy().astype(np.float32), lv=lv, kept=np.asarray(kept), S=S,
                                fit=a.fit, intensity=a.intensity)
            del ws
            continue
        got = calid_volume(ws, out, sid)
        if got is None:
            print('no dense stack for', sid, flush=True)
            del ws
            continue
        rend, seconds, lv = got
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
    if not score:
        files.write_json(dict(args=vars(a), subjects=len(picked), holdout=hold.value), out / 'config.json')
        print('exported', len(list((out / 'inputs').glob('*.npz'))), 'stacks to', out / 'inputs')


if __name__ == '__main__':
    main()
