"""Real model outputs for the perception-distortion figure (assets/pd_figure/assets): one observation (validation
subject --index, Figure 1's, every other SAX slice given; its middle withheld slice), sampled with the models trained
with rendering-loss weight w_max = 5 and w_max = 50 (ours; the models of the paper's weight sweep, Fig. 4), 4 seeds
each (as Fig. 4), 50 Euler steps, lambda_PG = 0. No samples are averaged, with one exception that the user asked for
(2026-12-04, Figure 1 (c), the card of the posterior mean): --mean-samples M also writes the pixel-wise average of M
samples of the w_max = 5 model as an estimate of the posterior mean.

  w<w>_gauss.png        the Gaussians of sample 0 within 5 mm of the ventricles, 1-sigma ellipsoids coloured by their
                        intensity, in the camera of Figure 1 (a)
  w<w>_render.png       the withheld slice rendered from sample 0, and w<w>_render_zoom.png
  w<w>_spread.png       standard deviation between the 4 samples on that slice (common scale for both weights)
  acquired.png          the acquired image of the slice (not given), and acquired_zoom.png
  w5_mean<M>_render.png --mean-samples M: the average of the renders of M samples (seeds 0 .. M - 1) of the w_max = 5 model
  meta.json             squared error, PSNR and LPIPS of sample 0, mean standard deviation over the region

    PYTHONPATH=$PWD python scripts/analysis/pd_figure_assets.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import nibabel as nib
import numpy as np
import torch
from PIL import Image
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'eval'))
from figure1_assets import Canvas, display, ellipsoids, save_gray, unit  # noqa: E402
from paper_qualitative import setup  # noqa: E402

from cardiac_eval import metrics as ce  # noqa: E402
from cardiac_eval.sax import parse_la_views  # noqa: E402
from gaussgen.generative_prior.cardiac import slice_render as sr  # noqa: E402
from gaussgen.generative_prior.cardiac.probe_world import WorldSubject, sample_prior  # noqa: E402

OUT = Path('assets/pd_figure/assets')
MODELS = [('5', 'runs/lrz_ckpt/h2_rs5'), ('50', 'runs/lrz_ckpt/h2_latest')]       # as WEIGHTS in paper_qualitative.py
STOPS = {'5': np.array([[0.02, 0.24, 0.30], [0.03, 0.45, 0.50], [0.20, 0.66, 0.68], [0.62, 0.88, 0.88]]),     # teal
         '50': np.array([[0.20, 0.12, 0.36], [0.38, 0.27, 0.60], [0.60, 0.50, 0.80], [0.86, 0.81, 0.95]])}    # purple
NP = 1344                                                                         # display pixels of a slice tile
SPREAD_MAX = 0.12                                                                 # standard deviation at full colour


def ramp(t, stops):
    t = np.clip(t, 0, 1) * (len(stops) - 1)
    i = np.minimum(t.astype(int), len(stops) - 2)
    return stops[i] * (1 - (t - i))[:, None] + stops[i + 1] * (t - i)[:, None]


def geometry(p):
    t = torch.as_tensor(p[:, :10], dtype=torch.float32)
    L = sr.chol_L(t).double().numpy()
    st = sr.chol_state(t)
    inten = next(np.asarray(val).reshape(len(p), -1)[:, 0] for key, val in st.items() if 'int' in key or 'feat' in key or 'amp' in key)
    return (t[:, :3] * sr.LAYOUT['length_scale']).double().numpy(), L @ L.transpose(0, 2, 1), inten


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--index', type=int, default=3)
    ap.add_argument('--split', default='val')
    ap.add_argument('--out', default=None, help='default: assets/pd_figure/assets')
    ap.add_argument('--models', nargs=2, default=None, metavar='LABEL=RUN',
                    help="the model nearest to posterior sampling (label 5) and ours, e.g. 5=runs/selene/h2ot_rs5 150=runs/lrz_ckpt/h2_ot")
    ap.add_argument('--seeds', type=int, default=4)
    ap.add_argument('--field', type=float, default=96.0, help='side (mm) of the slice tiles around the heart')
    ap.add_argument('--mean-samples', type=int, default=0,
                    help='also the average of this many samples of the w_max = 5 model on the slice (an estimate of the posterior mean)')
    a = ap.parse_args()
    global OUT, MODELS
    OUT = Path(a.out) if a.out else OUT
    MODELS = [tuple(m.split('=', 1)) for m in a.models] if a.models else MODELS
    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device('cuda')
    meta, renders, gt_cache = dict(subject_index=a.index, split=a.split, seeds=a.seeds, steps=50, field_mm=a.field), {}, {}
    for w, path in MODELS:
        run, cfg, ds, gfn = setup(path, dev, a.split)
        sid = list(ds.ids)[a.index]
        ws = WorldSubject(ds, sid, dev, 'stride2', ['psnr'], parse_la_views('none'))
        e = ds.conditioning(sid)
        S = ws.sax.n_slices(0)
        n_draw = max(a.seeds, a.mean_samples) if w == '5' else a.seeds          # the extra samples only enter the average
        params = [sample_prior(run['den'], run['cond'], cfg, ds, e, ws.kept, dev, gfn, s, stats=run['stats']) for s in range(n_draw)]
        if not gt_cache:                                                          # subject geometry, once
            nii = nib.load(str(Path(ds.image_root) / sid / 'SAX_seg.nii.gz'))
            seg = np.asarray(nii.dataobj); seg = seg[..., 0] if seg.ndim == 4 else seg
            aff = nii.affine
            heart = (aff @ np.c_[np.argwhere(seg > 0).mean(0)[None], 1].T)[:3, 0]
            R = np.asarray(json.load(open(Path(ds.image_root) / sid / 'SAX_centre.json'))['scanner_to_world'], np.float64)[:3, :3]
            n_apex = np.array([0.0, 0.0, 1.0])
            ant = R[:, 1]
            side0 = unit(ant - (ant @ n_apex) * n_apex)
            left = unit(-R[:, 0] + (R[:, 0] @ n_apex) * n_apex)
            side = unit(np.cos(np.radians(55)) * side0 + np.sin(np.radians(55)) * left)
            wv = unit(np.cos(np.radians(18)) * side - np.sin(np.radians(18)) * n_apex)
            v = unit(-n_apex - (-n_apex @ wv) * wv)
            kh = min(ws.held, key=lambda q: abs(q - S / 2))
            p = ws.sax.planes(0)[kh]
            Ap = np.asarray(p['A'].cpu(), np.float64)
            gt_cache = dict(seg=seg, aff=aff, heart=heart, ant=ant, n_apex=n_apex, cam=(np.cross(v, wv), v, wv), kh=kh, Ap=Ap,
                            org=Ap[:, 3] + float(p['k']) * Ap[:, 2], m=p['mask'].cpu().numpy(), gt=ws.sax.plane_image(p, [0])[0].cpu().numpy(),
                            dist=ndi.distance_transform_edt(seg == 0, sampling=np.linalg.norm(aff[:3, :3], axis=0)))
            meta.update(sid=str(sid), slice=int(kh))
        g = gt_cache
        p = ws.sax.planes(0)[g['kh']]
        xs = np.stack([ws.render_of(q)(p, [0])[0].cpu().numpy() for q in params])
        if w == '5' and a.mean_samples:
            mean_img = xs[:a.mean_samples].mean(0)
            mm_ = g['m']
            mse_m = float(((mean_img - g['gt'])[mm_] ** 2).mean())
            meta['w5_mean'] = dict(samples=int(a.mean_samples), mse=mse_m, psnr=float(10 * np.log10(1 / mse_m)),
                                   mse_single_mean=float(np.mean([((x - g['gt'])[mm_] ** 2).mean() for x in xs[:a.mean_samples]])))
            renders['5_mean'] = mean_img
        xs, params = xs[:a.seeds], params[:a.seeds]
        renders[w] = xs
        # the Gaussians of sample 0 near the ventricles
        mu, prec, inten = geometry(params[0])
        ijk = np.rint((np.linalg.inv(g['aff']) @ np.c_[mu, np.ones(len(mu))].T)[:3].T).astype(int)
        ok = np.all((ijk >= 0) & (ijk < np.array(g['seg'].shape)), 1)
        dd = np.full(len(mu), 1e3); dd[ok] = g['dist'][ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]]
        near = (dd <= 5.0) & (1.0 / np.sqrt(np.linalg.eigvalsh(prec)[:, 0]) < 22)
        lo, hi = np.percentile(inten[near], [3, 97])
        cv = Canvas(g['cam'], g['heart'], 50, 54, 16)
        ellipsoids(cv, mu[near], prec[near], ramp((inten[near] - lo) / (hi - lo + 1e-9), STOPS.get(w, STOPS['50'])), np.full(near.sum(), 0.82))
        cv.save(OUT / f'w{w}_gauss.png')
        lp = ce.LPIPS(dev)
        m = g['m']
        pi = ce.blackout(torch.as_tensor(xs[0] * m).float(), torch.as_tensor(m)).to(dev)
        gi = ce.blackout(torch.as_tensor(g['gt'] * m).float(), torch.as_tensor(m)).to(dev)
        mse = float(((xs[0] - g['gt'])[m] ** 2).mean())
        meta[f'w{w}'] = dict(model=f"{run['name']}@{run['step']}", mse_sample0=mse, psnr_sample0=float(10 * np.log10(1 / mse)),
                             lpips_sample0=float(lp(pi, gi)[0]), std_mean=float(xs.std(0)[m].mean()), gaussians_drawn=int(near.sum()))
        del run, ws
        torch.cuda.empty_cache()
    # tiles: sample 0 of each weight, the acquired image, the spread; the zoom where the w_max = 5 samples differ most
    g = gt_cache
    disp = lambda im, order=3: display(im, g['Ap'], g['org'], g['heart'], g['n_apex'], g['ant'], size=a.field, n=NP, order=order)   # noqa: E731
    dm = disp(g['m'].astype(float), 1) > 0.5
    hm = ndi.binary_dilation(disp((g['seg'][..., g['kh']] > 0).astype(float), 1) > 0.5, iterations=NP // 60)
    sd5 = ndi.gaussian_filter(disp(renders['5'].std(0) * g['m'], 1) * dm, 36)
    zr, zc = np.unravel_index(np.argmax(sd5 * hm), sd5.shape)
    zw = NP // 3
    z0r, z0c = int(np.clip(zr - zw // 2, 0, NP - zw)), int(np.clip(zc - zw // 2, 0, NP - zw))
    meta['zoom'] = dict(row=z0r, col=z0c, size=zw, of=NP, why='largest standard deviation between the w_max = 5 samples within the ventricles of the slice')
    cmap = matplotlib.colormaps['magma']
    extra = [(f'w5_mean{a.mean_samples}_render', renders['5_mean'])] if '5_mean' in renders else []
    for stem, im in [('acquired', g['gt'])] + [(f'w{w}_render', renders[w][0]) for w, _ in MODELS] + extra:
        tile = np.where(dm, disp(im * g['m']), 0.0)
        save_gray(tile, OUT / f'{stem}.png')
        save_gray(tile[z0r:z0r + zw, z0c:z0c + zw], OUT / f'{stem}_zoom.png')
    for w, _ in MODELS:
        sd = np.clip(disp(renders[w].std(0) * g['m'], 1) / SPREAD_MAX, 0, 1) * dm
        Image.fromarray((cmap(sd)[..., :3] * 255).astype(np.uint8)).save(OUT / f'w{w}_spread.png')
    meta['spread_scale'] = f'magma, 0 to {SPREAD_MAX} (intensity units)'
    json.dump(meta, open(OUT / 'meta.json', 'w'), indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == '__main__':
    main()
