"""Qualitative figures of the paper in one layout (assets/VISUALIZATION.md): compact grids without gaps, grayscale
images in [0, 1], |error| in magma up to 0.35, standard deviation between samples in magma up to 0.12, the metrics of
a panel in the upper left corner of its image (mode methods: PSNR / LPIPS, yellow) or in a strip below its error map. Val split; the given slices follow --holdout.

  methods   one withheld SAX slice and the 2-, 3-, 4-chamber views of a subject: acquired | per method image and
            |error|; below each pair PSNR / SSIM / LPIPS of the panel.
  weights   models trained with different rendering-loss weights      } columns: acquired | one per variant;
  steps     the default model with different numbers of sampling steps } rows: image, |error|, std between samples
  guidance  the default model without and with photometric guidance    } of a withheld slice (and further planes)

    python scripts/eval/paper_qualitative.py --mode methods --holdout stride2 --index 3 0 --out assets/visuals/paper
    python scripts/eval/paper_qualitative.py --mode weights --index 3 --out assets/visuals/paper
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from guidance_sweep_clean import SCHEDULES, sample as guided_sample  # noqa: E402
from heldout_world import guidance_fn, load_run  # noqa: E402
from presentation_qualitative import ROOT, baselines, inr  # noqa: E402
from calid_heldout import calid_volume  # noqa: E402
from dmcvr_heldout import dmcvr_volume  # noqa: E402

from cardiac_eval import metrics as ce  # noqa: E402
from cardiac_eval.sax import parse_la_views  # noqa: E402
from gaussgen.generative_prior.cardiac import slice_render as sr  # noqa: E402
from gaussgen.generative_prior.cardiac.data_world import WorldGaussianDataset  # noqa: E402
from gaussgen.generative_prior.cardiac.probe_world import WorldSubject, sample_prior  # noqa: E402

BLUE, INK = '#0065BD', '#222222'
YELLOW = '#FFE600'                                                          # metrics written into an image
FS = 7.0                                                                    # pt at the final width
WIDTH = 6.0                                                                 # in: the text width of the paper
ERR_MAX, STD_MAX = 0.35, 0.12
VAR_MAX = 15.0                     # --spread var: variance between samples in 1e-3 (the unit of Fig. 4 (b)), magma up to this
HOS = ('stride2', 'stride3', 'stride4')
VIEW = {'2ch': '2-chamber', '3ch': '3-chamber', '4ch': '4-chamber'}
WEIGHTS = [('0', 'runs/selene/h2ot_rs0'), ('5', 'runs/selene/h2ot_rs5'), ('12.5', 'runs/selene/h2ot_rs12p5'), ('25', 'runs/selene/h2ot_rs25'),
           ('50', 'runs/selene/h2ot_rs50'), ('75', 'runs/selene/h2_rs75'), ('150 (ours)', 'runs/lrz_ckpt/h2_ot')]
# the Hungarian sweep; 150 = the final model h2_ot (2026-12-09; the sweep's own run at 150: runs/selene/h2_rs150)
METHOD_LABEL = {'Per-subject\nGaussian fitting': 'Gaussian fitting', 'Per-subject\nSIREN': 'SIREN',
                'Meta-learned\ninitialisation': 'Meta-learned init.'}


def setup(run_dir, dev, split='val'):
    run = load_run(Path(run_dir), dev)
    cfg = run['cfg']
    cfg.n_sampling_steps, cfg.lambda_pg = 50, 0.0
    ds = WorldGaussianDataset(cfg.world_gaussians, cfg.world_images, split, image_size=cfg.image_size, stats=run['stats'])
    sr.set_layout('chol', ds.length_scale_mm, ds.min_scale_mm, ds.max_scale_mm, additive=ds.additive)
    sr.set_psf(bool(getattr(cfg, 'render_psf', False)), 8.0, ds.length_scale_mm)
    sr.set_render_method(getattr(cfg, 'render_method', ds.render_method))
    return run, cfg, ds, guidance_fn(run, dev)


def bbox(m, pad=2):
    ys, xs = np.where(m)
    return (max(ys.min() - pad, 0), min(ys.max() + pad + 1, m.shape[0]), max(xs.min() - pad, 0), min(xs.max() + pad + 1, m.shape[1]))


def scores(im, gt, m, lp):
    mse = float(((im - gt)[m] ** 2).mean())
    return (10 * np.log10(1.0 / max(mse, 1e-12)), ce.ssim2d(im, gt, m),
            float(lp(ce.blackout(torch.as_tensor(im), m), ce.blackout(torch.as_tensor(gt), m))[0]))


class Grid:
    """Cells placed by hand: columns of equal width (gaps in inches given per column), rows of the height their image
    needs, an optional text strip below a row."""

    def __init__(self, col_gaps, row_aspects, strips, left=0.2, top=0.2, gap=0.012, strip=0.13):
        n = len(col_gaps)
        self.cw = (WIDTH - left - sum(col_gaps)) / n
        self.x = [left + sum(col_gaps[:i + 1]) + i * self.cw for i in range(n)]
        hs = [self.cw * a for a in row_aspects]
        self.h = hs
        y, self.y, self.ys = top, [], []
        for h, s in zip(hs, strips):
            self.y.append(y); y += h
            self.ys.append(y); y += (strip if s else gap)
        self.H, self.strip, self.left, self.top = y, strip, left, top
        self.fig = plt.figure(figsize=(WIDTH, self.H), dpi=400)             # the resolution of save(): text extents are measured as drawn

    def ax(self, r, c):
        a = self.fig.add_axes([self.x[c] / WIDTH, 1 - (self.y[r] + self.h[r]) / self.H, self.cw / WIDTH, self.h[r] / self.H])
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(False)
        return a

    def show(self, r, c, im, box, m=None, cmap='gray', vmax=1.0):
        y0, y1, x0, x1 = box
        im = im if m is None else np.where(m, im, 0)
        a = self.ax(r, c)
        a.imshow(im[y0:y1, x0:x1], cmap=cmap, vmin=0, vmax=vmax, aspect='auto', interpolation='nearest')
        return a

    def corner_text(self, a, s, fontsize=FS - 1.2):
        """The metrics of a panel inside its image, upper left corner (yellow with a thin dark outline; the size is
        reduced until the text fits into the image width)."""
        import matplotlib.patheffects as pe
        t = a.text(0.035, 0.965, s, transform=a.transAxes, ha='left', va='top', color=YELLOW, fontsize=fontsize, weight='bold',
                   path_effects=[pe.withStroke(linewidth=0.9, foreground='black')])
        rd = self.fig.canvas.get_renderer()
        while t.get_window_extent(rd).width > 0.86 * a.get_window_extent(rd).width and t.get_fontsize() > 3.5:
            t.set_fontsize(t.get_fontsize() - 0.2)
        return t

    def strip_text(self, r, c0, c1, s, **kw):
        x = (self.x[c0] + self.x[c1] + self.cw) / 2
        self.fig.text(x / WIDTH, 1 - (self.ys[r] + self.strip * 0.52) / self.H, s, ha='center', va='center',
                      **{'color': INK, 'fontsize': FS - 0.5, **kw})

    def header(self, c0, c1, s, **kw):
        x = (self.x[c0] + self.x[c1] + self.cw) / 2
        self.fig.text(x / WIDTH, 1 - (self.top - 0.04) / self.H, s, ha='center', va='bottom', **{'color': INK, 'fontsize': FS, 'linespacing': 1.0, **kw})

    def row_label(self, r0, r1, s, fontsize=FS, dx=0.0):
        y = (self.y[r0] + self.y[r1] + self.h[r1]) / 2
        self.fig.text((self.left - 0.05 - dx) / WIDTH, 1 - y / self.H, s, ha='right', va='center', rotation=90, fontsize=fontsize, color=INK,
                      linespacing=1.0, multialignment='center')

    def colorbar(self, r, c, cmap, vmax, label, at=0.62, fs=FS - 1, title=None, span=(0.1, 0.9), width=0.07):
        """A short vertical colourbar in the (empty) cell (r, c), its left edge at the fraction `at` of the cell, from the
        fraction span[0] to span[1] of the cell's height (from the bottom); `title`: a line of text above it."""
        a = self.fig.add_axes([(self.x[c] + at * self.cw) / WIDTH, 1 - (self.y[r] + span[1] * self.h[r]) / self.H, width * self.cw / WIDTH,
                               (span[1] - span[0]) * self.h[r] / self.H])
        if title:
            a.set_title(title, fontsize=fs, color=INK, pad=2.5)
        a.imshow(np.linspace(1, 0, 64)[:, None], cmap=cmap, aspect='auto', extent=(0, 1, 0, vmax))
        a.set_xticks([]); a.yaxis.tick_right(); a.set_yticks([0, vmax]); a.tick_params(labelsize=fs, length=2, pad=1.5)
        for s in a.spines.values():
            s.set_linewidth(0.4)

    def save(self, path):
        self.fig.savefig(path, dpi=400); plt.close(self.fig)
        print('wrote', path, flush=True)


def planes_of(ws, k_held, views=('2ch', '3ch', '4ch'), k_obs=None):
    """[(label, plane, acquired image, mask, box)] of the withheld slice k_held, optionally an observed slice, the views."""
    out = []
    la = {q['view']: q for q in ws.sax.la_planes(0)}
    items = ([('observed slice', ws.sax.planes(0)[k_obs])] if k_obs is not None else []) + [('withheld slice', ws.sax.planes(0)[k_held])]
    items += [(VIEW[v], la[v]) for v in views if v in la]
    for lab, p in items:
        m = p['mask'].cpu().numpy()
        out.append((lab, p, ws.sax.plane_image(p, [0])[0].cpu().numpy(), m, bbox(m)))
    return out


def common_slice(ds, sid, dev):
    held, S = {}, None
    for ho in HOS:
        w = WorldSubject(ds, sid, dev, ho, ['psnr'], parse_la_views('4ch'))
        held[ho], S = set(w.held), w.sax.n_slices(0)
        del w
    common = [k for k in range(1, S - 1) if all(k in held[h] for h in HOS)]
    return {h: (min(common, key=lambda x: abs(x - S / 2)) if common else min(held[h], key=lambda x: abs(x - S / 2))) for h in HOS}


def figure_methods(a, dev, lp):
    from gaussgen.dmcvr import load_dmcvr
    run, cfg, ds, gfn = setup(a.run, dev, a.split)
    cfg.n_sampling_steps = a.steps
    dm = load_dmcvr(device=dev) if 'DMCVR' in a.methods else None
    for i in a.index:
        sid = list(ds.ids)[i]
        k = common_slice(ds, sid, dev)[a.holdout]
        ws = WorldSubject(ds, sid, dev, a.holdout, ['psnr'], parse_la_views('2ch,3ch,4ch'))
        rend = {METHOD_LABEL[n]: r for n, r in baselines(sid, a.holdout, ws.sax, dev, split=a.split).items()}
        if dm is not None:
            rend['DMCVR'] = dmcvr_volume(dm, ds, ws, sid, ddim_steps=a.dmcvr_steps)[0]
        # HyperDiff: the sample of the generative prior over SIREN weights (the HyperDiffusion-style baseline; every other slice only)
        hd = ROOT / a.hyperdiff / f"{a.hyperdiff_infer}/{a.split}_ho-{a.holdout.replace('stride', 'every')}/samples/{sid}.pt"
        if a.hyperdiff_dir:                                                 # our own runs of its inference (every 3rd / 4th slice)
            hd = Path(a.hyperdiff_dir) / f'{a.split}_ho-{a.holdout}/samples/{sid}.pt'
        if 'HyperDiff' in a.methods and hd.exists():
            rend['HyperDiff'] = inr(hd, ws.sax, dev)
        got = calid_volume(ws, Path(a.calid) / f'{a.split}_ho-{a.holdout}', sid)
        if got is not None:
            rend['CaLID'] = got[0]
        rend = {n: rend[n] for n in a.methods if n in rend}
        rend['Ours'] = ws.render_of(sample_prior(run['den'], run['cond'], cfg, ds, ds.conditioning(sid), ws.kept, dev, gfn, 0, stats=run['stats']))
        pl = planes_of(ws, k)
        gaps = [0.0] + [0.045, 0.012] * len(rend)
        g = Grid(gaps, [(b[1] - b[0]) / (b[3] - b[2]) for _, _, _, _, b in pl], [False] * len(pl), left=0.3)   # no text strips: the metrics are in the images
        g.header(0, 0, 'Acquired')
        for j, name in enumerate(rend):
            g.header(1 + 2 * j, 2 + 2 * j, name, **(dict(color=BLUE, weight='bold') if name == 'Ours' else {}))
        for r, (lab, p, gt, m, box) in enumerate(pl):
            a_gt = g.show(r, 0, gt, box, None if r else m)                  # the long-axis views: the acquired image in full
            if r == 0:                                                      # the key of the numbers in the corners (
                g.corner_text(a_gt, 'PSNR / LPIPS')                         # not in the caption), where they stand in every other panel
            g.row_label(r, r, 'withheld' if lab == 'withheld slice' else lab, fontsize=FS - 0.5)   # 'withheld' only
            for j, (name, fn) in enumerate(rend.items()):
                im = fn(p, [0])[0].cpu().numpy()
                a_im = g.show(r, 1 + 2 * j, im, box, m)
                g.show(r, 2 + 2 * j, np.abs(im - gt), box, m, 'magma', ERR_MAX)
                ps, ss, lpv = scores(im, gt, m, lp)
                g.corner_text(a_im, f'{ps:.1f} dB / {lpv:.3f}')            # PSNR / LPIPS of the panel, in the reconstruction
        g.save(Path(a.out) / f'qual_methods_{a.holdout}_{chr(ord("A") + i)}.png')
        del ws


def figure_variants(a, dev, lp):
    """Columns: acquired | variants. Rows per plane: image, |error| (PSNR, LPIPS below), std between samples."""
    i = a.index[0]
    # weights: image and spread only, the numbers inside the panels (upper left, yellow), no |error| row and no text strips
    spec = {'weights': dict(rows=[('withheld slice', ('img', 'std'))], views=()),
            'steps': dict(rows=[('withheld slice', ('img', 'err', 'std')), ('4-chamber', ('img', 'err'))], views=('4ch',)),
            'guidance': dict(rows=[('observed slice', ('img', 'err')), ('withheld slice', ('img', 'err', 'std')), ('4-chamber', ('img', 'err'))],
                             views=('4ch',))}[a.mode]
    out, pl, ours = {}, None, None

    def collect(label, ws, sampler):
        rs = [ws.render_of(sampler(s)) for s in range(a.seeds)]
        out[label] = {lab: np.stack([r(p, [0])[0].cpu().numpy() for r in rs]) for lab, p, _, _, _ in pl}
        print('sampled', label, flush=True)

    def subject(ds):
        sid = list(ds.ids)[i]
        ws = WorldSubject(ds, sid, dev, 'stride2', ['psnr'], parse_la_views('2ch,3ch,4ch'))
        S = ws.sax.n_slices(0)
        kh = min(ws.held, key=lambda x: abs(x - S / 2))
        ko = min(ws.kept, key=lambda x: abs(x - S / 2)) if a.mode == 'guidance' else None
        return sid, ws, planes_of(ws, kh, spec['views'], ko)

    if a.mode == 'weights':
        for w, path in ([tuple(q.split('=', 1)) for q in a.weights] if a.weights else WEIGHTS):
            run, cfg, ds, gfn = setup(path, dev, a.split)
            sid, ws, pl = subject(ds)
            collect(f'$\\alpha={w.split()[0]}$' + (' (ours)' if 'ours' in w else ''), ws,
                    lambda s: sample_prior(run['den'], run['cond'], cfg, ds, ds.conditioning(sid), ws.kept, dev, gfn, s, stats=run['stats']))
            del run; torch.cuda.empty_cache()
        ours = next((k for k in out if 'ours' in k), None)               # the highlighted column: only a label that says '(ours)'
    else:
        run, cfg, ds, gfn = setup(a.run, dev, a.split)
        sid, ws, pl = subject(ds)
        e = ds.conditioning(sid)
        if a.mode == 'steps':
            for n in (2, 5, 10, 25, 50, 100):
                cfg.n_sampling_steps = n
                collect(f'{n} steps' + (' (default)' if n == 50 else ''), ws,
                        lambda s: sample_prior(run['den'], run['cond'], cfg, ds, e, ws.kept, dev, gfn, s, stats=run['stats']))
            ours = '50 steps (default)'
        else:
            ki = torch.as_tensor(ws.kept)
            sl, geo, reg = ds._resize(e['slices'][ki], e['geometry'][ki], e['region'][ki])
            gd = gfn({'slices': sl, 'geometry': geo, 'region': reg, 'mask': torch.ones(len(ki), dtype=torch.bool)})
            with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
                tok = run['cond'](sl[None].to(dev), geo[None].to(dev), None)
            for n in (0, 50, 200, 2000):
                def smp(s, n=n):
                    with torch.no_grad():
                        return guided_sample(run, cfg, gd, tok, dev, s, 2.0 if n else 0.0, SCHEDULES['late80'], 100,
                                             kind=f'inner{n}' if n else 'plain')
                collect('no guidance' if n == 0 else f'$n={n}$', ws, smp)
            ours = 'no guidance'
    kinds = [(lab, k) for lab, ks in spec['rows'] for k in ks]
    by = {lab: (gt, m, box) for lab, _, gt, m, box in pl}
    many = len(out) > 7                                                     # narrow columns: smaller text, '(ours)' on its own line
    corner = a.mode == 'weights'                                            # the numbers in the panels instead of strips below them
    fs = FS * (min(1.0, 7.8 / (len(out) + 1)) if many else 1.0)
    g = Grid([0.0] + [0.012] * len(out), [(by[lab][2][1] - by[lab][2][0]) / (by[lab][2][3] - by[lab][2][2]) for lab, _ in kinds],
             [k != 'img' and not corner for _, k in kinds], left=0.33, top=0.28 if many and ours else 0.2)
    # weights mode: which slice it is goes under 'Acquired' instead of a vertical label at the left
    g.header(0, 0, 'Acquired\n(withheld during inference)' if corner else 'Acquired', fontsize=fs * (0.8 if corner else 1.0))
    for c, name in enumerate(out, 1):
        g.header(c, c, '(ours)\n' + name.replace(' (ours)', '') if many and name == ours else name, fontsize=fs,
                 **(dict(color=BLUE, weight='bold') if name == ours else {}))
    r0, cfs = 0, FS - 1.2                                                   # cfs: size of the numbers written into the panels
    for lab, ks in ([] if corner else spec['rows']):
        g.fig.text(0.07 / WIDTH, 1 - (g.y[r0] + g.y[r0 + len(ks) - 1] + g.h[r0 + len(ks) - 1]) / 2 / g.H, lab, ha='center', va='center',
                   rotation=90, fontsize=FS, color=INK, weight='bold')
        r0 += len(ks)
    for r, (lab, kind) in enumerate(kinds):
        gt, m, box = by[lab]
        spread = 'variance\n($10^{-3}$)' if a.spread == 'var' else 'std between\nsamples'
        # weights mode: the std label a little further left, clear of its colourbar
        g.row_label(r, r, {'img': 'image', 'err': '|error|', 'std': spread}[kind], dx=0.06 if (corner and kind == 'std') else 0.0)
        if kind == 'img':
            a_key = g.show(r, 0, gt, box, m if 'slice' in lab else None)
        else:
            g.colorbar(r, 0, 'magma', ERR_MAX if kind == 'err' else (VAR_MAX if a.spread == 'var' else STD_MAX), '|error|' if kind == 'err' else spread,
                       at=0.36 if many else 0.62,
                       # weights mode: a smaller bar, 'mean std' above it (no means in the panels any more)
                       **(dict(title='mean std', span=(0.12, 0.68), width=0.06, fs=fs - 1.6) if (corner and kind == 'std') else dict(fs=fs - 1)))
        for c, name in enumerate(out, 1):
            x = out[name][lab]
            kw = dict(color=BLUE, weight='bold') if name == ours else {}
            if kind == 'img':
                a_im = g.show(r, c, x[0], box, m)
                if corner:
                    ps, ss, lpv = scores(x[0], gt, m, lp)
                    cfs = min(cfs, g.corner_text(a_im, f'{ps:.1f} dB / {lpv:.3f}', fontsize=cfs).get_fontsize())   # one size for all panels
            elif kind == 'err':
                g.show(r, c, np.abs(x[0] - gt), box, m, 'magma', ERR_MAX)
                ps, ss, lpv = scores(x[0], gt, m, lp)
                g.strip_text(r, c, c, f'{ps:.1f} dB / {lpv:.3f}', fontsize=fs - 0.5, **kw)
            else:
                if a.spread == 'var':                                       # unbiased over the samples, as variance_decomposition.py
                    sd, vmax, fmt = x.var(0, ddof=1) * 1e3, VAR_MAX, '{:.1f}'
                else:
                    sd, vmax, fmt = x.std(0), STD_MAX, '{:.3f}'
                a_sd = g.show(r, c, sd, box, m, 'magma', vmax)
                if corner:                                                  # weights mode: no mean in the panels
                    pass
                else:
                    g.strip_text(r, c, c, f'mean {sd[m].mean():.3f}', fontsize=fs - 0.5, **kw)
    if corner and 'a_key' in locals():                                     # the key of the numbers, in their size
        g.corner_text(a_key, 'PSNR / LPIPS', fontsize=cfs)
    g.save(Path(a.out) / f'qual_{a.mode}_{chr(ord("A") + i)}.png')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mode', required=True, choices=('methods', 'weights', 'steps', 'guidance'))
    ap.add_argument('--run', default='runs/lrz_ckpt/h2')
    ap.add_argument('--split', default='val')
    ap.add_argument('--out', default='assets/visuals/paper')
    ap.add_argument('--holdout', default='stride2')
    ap.add_argument('--index', type=int, nargs='+', default=[3], help='indices of the val subjects (3 = subject D)')
    ap.add_argument('--seeds', type=int, default=4)
    ap.add_argument('--weights', nargs='+', default=None, metavar='LABEL=RUN',
                    help="mode weights: the models instead of WEIGHTS, e.g. '0=runs/selene/h2ot_rs0/checkpoints/step_0131072.pt'; "
                         "'(ours)' in a label marks the highlighted column")
    ap.add_argument('--methods', nargs='+', default=['Gaussian fitting', 'Meta-learned init.', 'DMCVR', 'CaLID'],
                    help='the baselines of mode methods, in column order (also: SIREN, HyperDiff)')
    ap.add_argument('--hyperdiff', default='gen_inr/compr_12/100_B_init_rls50_eulerSteps25', help='the INR-weight prior run under compression_results (method HyperDiff)')
    ap.add_argument('--spread', default='std', choices=('std', 'var'), help='the spread between samples: standard deviation or variance (1e-3)')
    ap.add_argument('--hyperdiff-dir', default=None, help='instead: a folder with <split>_ho-<holdout>/samples/<subject>.pt '
                    '(runs/final_eval/hyperdiffusion/infer25: our runs of its inference with every 3rd / 4th slice given)')
    ap.add_argument('--hyperdiff-infer', default='infer_last', help="its inference folder: infer_best (best-validation checkpoint) or infer_last (last checkpoint)")
    ap.add_argument('--calid', default='runs/presentation_eval/grid_baselines/calid_s10', help='the dense CaLID stacks (10 DDIM steps)')
    ap.add_argument('--steps', type=int, default=10, help='mode methods: Euler steps of our model')
    ap.add_argument('--dmcvr-steps', type=int, default=10, help='mode methods: DDIM steps of DMCVR')
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': ['Liberation Sans', 'DejaVu Sans'], 'figure.facecolor': 'white', 'mathtext.fontset': 'dejavusans'})
    dev = torch.device('cuda')
    lp = ce.LPIPS(dev)
    (figure_methods if a.mode == 'methods' else figure_variants)(a, dev, lp)


if __name__ == '__main__':
    main()
