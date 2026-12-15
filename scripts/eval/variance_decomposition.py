"""The terms of the error decomposition E||x - x_hat||^2 = bias + tr(Sigma_hat) + irreducible, measured on the withheld
slices for the models trained with different rendering-loss weights (validation set, every other slice withheld):
per subject, from S samples of the same observation,
    mse     the mean squared error of a single sample (mean over the samples),
    var     the variance between samples per pixel, unbiased (tr(Sigma_hat) / number of pixels),
    mse_mean the mean squared error of the mean of the S samples (= bias + irreducible + var / S),
all over the pixels of the sampling region on the withheld slices. rest = mse - var estimates bias + irreducible.

    python scripts/eval/variance_decomposition.py --out assets/results/render_weight/variance_decomposition.json
    # only some models, merged into an existing file (label=run folder):
    python scripts/eval/variance_decomposition.py --weights 75=runs/selene/h2_rs75 150=runs/selene/h2_rs150
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_qualitative import WEIGHTS, setup  # noqa: E402

from cardiac_eval.sax import parse_la_views  # noqa: E402
from gaussgen.generative_prior.cardiac.probe_world import WorldSubject, sample_prior  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default='assets/results/render_weight/variance_decomposition.json')
    ap.add_argument('--subjects', type=int, default=50)
    ap.add_argument('--seeds', type=int, default=4)
    ap.add_argument('--steps', type=int, default=50)
    ap.add_argument('--split', default='val')
    ap.add_argument('--weights', nargs='*', default=None, metavar='LABEL=RUN',
                    help='only these models, merged into --out if it exists (default: all of paper_qualitative.WEIGHTS, written fresh)')
    a = ap.parse_args()
    dev = torch.device('cuda')
    todo = WEIGHTS if not a.weights else [tuple(w.split('=', 1)) for w in a.weights]
    res = json.load(open(a.out)) if a.weights and Path(a.out).exists() else {}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    for w, path in todo:
        run, cfg, ds, gfn = setup(path, dev, a.split)
        cfg.n_sampling_steps = a.steps
        rows = []
        for sid in list(ds.ids)[:a.subjects]:
            ws = WorldSubject(ds, sid, dev, 'stride2', ['psnr'], parse_la_views('none'))
            e = ds.conditioning(sid)
            rs = [ws.render_of(sample_prior(run['den'], run['cond'], cfg, ds, e, ws.kept, dev, gfn, s, stats=run['stats'])) for s in range(a.seeds)]
            x, g = [], []
            for k in ws.held:
                p = ws.sax.planes(0)[k]
                m = p['mask'].to(dev)
                x.append(torch.stack([r(p, [0])[0][m] for r in rs])); g.append(ws.sax.plane_image(p, [0])[0].to(dev)[m])
            x, g = torch.cat(x, 1).float(), torch.cat(g).float()              # (S, P), (P,)
            rows.append(dict(mse=float(((x - g) ** 2).mean()), var=float(x.var(0, unbiased=True).mean()),
                             mse_mean=float(((x.mean(0) - g) ** 2).mean()), std=float(x.std(0, unbiased=False).mean())))
            del ws
        key = w.split()[0]
        res[key] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        res[key].update(rest=res[key]['mse'] - res[key]['var'], subjects=len(rows), seeds=a.seeds, steps=a.steps, split=a.split, run=str(path), step=int(run['step']),
                        psnr=float(np.mean([10 * np.log10(1 / r['mse']) for r in rows])))
        print(key, {k: round(v, 5) if isinstance(v, float) else v for k, v in res[key].items()}, flush=True)
        json.dump(res, open(a.out, 'w'), indent=1)                           # after every model
        del run; torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
