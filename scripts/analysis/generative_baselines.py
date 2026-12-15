"""The generative densification baselines (DMCVR, CaLID) next to the other methods on the shared evaluation
(validation set, every 2nd / 3rd / 4th slice given): tables and charts.

Reads  runs/presentation_eval/grid_baselines/<method>/val_ho-<protocol>/cohort_summary.csv (scripts/eval/dmcvr_heldout.py,
       scripts/eval/calid_heldout.py), assets/results/baselines_val/baselines_metrics.csv and assets/results/h2_val.
Writes assets/results/generative_baselines/{metrics.csv, summary.md, table_rows.tex} and
       assets/visuals/generative_baselines/{heldout.pdf|png, long_axis.pdf|png}.

    python scripts/analysis/generative_baselines.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_charts as C  # noqa: E402  (the paper's chart style and colours)
import presentation_charts as P  # noqa: E402

EVAL = Path('runs/presentation_eval/grid_baselines')
RES, VIS = Path('assets/results/generative_baselines'), Path('assets/visuals/generative_baselines')
HOS = ['stride2', 'stride3', 'stride4']
HNAME = {'stride2': 'every 2nd', 'stride3': 'every 3rd', 'stride4': 'every 4th'}
NAME = {'linear': 'Linear interpolation', 'siren': 'SIREN', 'gauss_pou': 'Gaussian fitting', 'metalearn': 'Meta-learned init.',
        'feat_grid_cohort': 'Cohort feature grid', 'dmcvr': 'DMCVR', 'calid': 'CaLID', 'ours': 'Ours'}
ORDER = ['linear', 'siren', 'gauss_pou', 'metalearn', 'feat_grid_cohort', 'dmcvr', 'calid', 'ours']
STYLE = {'dmcvr': dict(color='#4D4D4D', marker='^', ls='-'), 'calid': dict(color='#000000', marker='s', ls='-')}
HELD = ['psnr_holdout', 'ssim_holdout', 'lpips_holdout', 'fid_holdout']
LA = ['psnr_la_2ch', 'psnr_la_3ch', 'psnr_la_4ch', 'psnr_la', 'ssim_la', 'lpips_la', 'fid_la']


def grid_rows(suffix=''):
    rows = []
    for m in ('dmcvr', 'calid'):
        for ho in HOS:
            f = EVAL / f'{m}{suffix}' / f'val_ho-{ho}' / 'cohort_summary.csv'
            if not f.exists():
                continue
            t = pd.read_csv(f)
            row = dict(method=m, holdout=ho, n=int(t.n.max()))
            for _, r in t.iterrows():
                row[r.metric] = r['mean']
            rows.append(row)
    return rows


def collect(steps10=False):
    """All methods per protocol. steps10: DMCVR, CaLID and ours each with 10 sampling steps (grid_baselines/*_s10,
    runs/presentation_eval/steps10) -> metrics_10steps.csv; else their first settings (20 / 8 / 50 steps)."""
    RES.mkdir(parents=True, exist_ok=True)
    rows = grid_rows('_s10' if steps10 else '')
    b = P.baseline_metrics(); b = b[b.C == 12]
    for m in ('siren', 'gauss_pou', 'metalearn', 'feat_grid_cohort'):
        for ho in HOS:
            t = b[(b.method == m) & (b.holdout == ho)]
            if len(t):
                rows.append(dict(t.iloc[0][['method', 'holdout', 'n', 'train_seconds'] + [k for k in HELD + LA if k in t.columns]]))
    tm = json.load(open('assets/results/h2_test/timing.json'))['time_s']['50']
    for ho in HOS:
        r = json.load(open(f'assets/results/h2_val/heldout_{ho}.json')); c = P.cohort_of('val', ho)
        o = dict(method='ours', holdout=ho, n=r['subjects'], train_seconds=tm)
        o.update({k: r['ours'][k]['mean'] for k in HELD + LA if k in r['ours']})
        o.update(fid_holdout=c.get('h2/fid_holdout'), fid_la=c.get('h2/fid_la'))
        f10 = Path(f'runs/presentation_eval/steps10/val_{ho}/h2/cohort_summary.csv')
        if steps10 and f10.exists():
            t10 = pd.read_csv(f10)
            o = dict(method='ours', holdout=ho, n=int(t10.n.max()), train_seconds=json.load(open('assets/results/h2_test/timing.json'))['time_s']['10'])
            o.update({q.metric: q['mean'] for _, q in t10.iterrows() if q.metric in HELD + LA})
        rows.append(o)
        li = dict(method='linear', holdout=ho, n=r['subjects'])
        li.update({k: r['linear'][k]['mean'] for k in HELD if k in r['linear']})
        li.update(fid_holdout=c.get('linear/fid_holdout'))
        rows.append(li)
    d = pd.DataFrame(rows)
    d['order'] = d.method.map(ORDER.index)
    d = d.sort_values(['holdout', 'order']).drop(columns='order')
    cols = ['method', 'holdout', 'n', 'train_seconds'] + [k for k in HELD + LA if k in d.columns]
    d[cols].round(4).to_csv(RES / ('metrics_10steps.csv' if steps10 else 'metrics.csv'), index=False)
    return d


def fmt(v, k):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return '--'
    return f'{v:.1f}' if k.startswith('fid') else (f'{v:.2f}' if k.startswith('psnr') else f'{v:.3f}')


def tables(d, steps10=False):
    L = ['# DMCVR and CaLID on the shared evaluation' + (': all three generative methods with 10 sampling steps' if steps10 else ''), '',
         'Validation set, 100 subjects. PSNR over the sampling region; SSIM and LPIPS on images black outside it; FID pooled '
         'over the cohort. DMCVR and CaLID: inputs padded to 128 px, LV blood pool at 0.5; their long-axis views are read from '
         'the densified stack by trilinear interpolation.', '']
    tex = []
    for ho in HOS:
        t = d[d.holdout == ho]
        L += [f'## {HNAME[ho]} slice given: withheld slices', '', '| method | PSNR | SSIM | LPIPS | FID | time (s) |', '|---|---|---|---|---|---|']
        for _, r in t.iterrows():
            ts = r.get('train_seconds')
            L.append(f"| {NAME[r.method]} | " + ' | '.join(fmt(r.get(k), k) for k in HELD) + f" | {'--' if pd.isna(ts) else f'{ts:.1f}'} |")
        L += ['', f'## {HNAME[ho]} slice given: long-axis views', '', '| method | 2ch | 3ch | 4ch | all | SSIM | LPIPS | FID |', '|---|---|---|---|---|---|---|---|']
        for _, r in t.iterrows():
            if r.method != 'linear':
                L.append(f"| {NAME[r.method]} | " + ' | '.join(fmt(r.get(k), k) for k in LA) + ' |')
        L.append('')
        for m in ('dmcvr', 'calid'):
            r = t[t.method == m]
            if len(r):
                r = r.iloc[0]
                tex += [f'% {NAME[m]}, {HNAME[ho]} slice given',
                        f'%   held-out (PSNR SSIM LPIPS FID time): ' + ' & '.join(fmt(r.get(k), k) for k in HELD) + f" & {r.train_seconds:.1f}\\,s \\\\",
                        f'%   long-axis (2ch 3ch 4ch all SSIM LPIPS FID): ' + ' & '.join(fmt(r.get(k), k) for k in LA) + ' \\\\']
    (RES / ('summary_10steps.md' if steps10 else 'summary.md')).write_text('\n'.join(L) + '\n')
    (RES / ('table_rows_10steps.tex' if steps10 else 'table_rows.tex')).write_text('\n'.join(tex) + '\n')
    print('\n'.join(L))


def chart(d, keys, names, fname, skip=()):
    C.style()
    x = np.arange(3)
    fig, axs = plt.subplots(1, len(keys), figsize=(C.W, 1.75))
    for j, (ax, k, name) in enumerate(zip(axs, keys, names)):
        for m in ORDER:
            if m in skip:
                continue
            v = [d[(d.method == m) & (d.holdout == h)][k].iloc[0] if len(d[(d.method == m) & (d.holdout == h)]) and k in d else np.nan for h in HOS]
            if np.all(pd.isna(v)):
                continue
            if m == 'ours':
                ax.plot(x, v, color=C.BLUE, lw=1.6, marker='o', ms=3.6, mec='white', mew=0.6, label='Ours', zorder=5)
            elif m == 'linear':
                ax.plot(x, v, color=C.GREY, ls=(0, (3, 1.5)), lw=0.9, marker='o', ms=2.6, label=NAME[m])
            elif m in STYLE:
                ax.plot(x, v, lw=1.2, ms=3.2, mec='white', mew=0.5, label=NAME[m], zorder=4, **STYLE[m])
            else:
                ax.plot(x, v, color=P.MCOL[m], lw=0.9, marker='o', ms=2.6, label=NAME[m])
        ax.set_xticks(x); ax.set_xticklabels(['2nd', '3rd', '4th']); ax.set_xlim(-0.25, 2.25)
        ax.set_xlabel('every $r$-th slice given'); ax.set_ylabel(name); C.panel(ax, j)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.17), columnspacing=1.2, handlelength=1.6)
    fig.tight_layout(w_pad=0.6)
    VIS.mkdir(parents=True, exist_ok=True)
    fig.savefig(VIS / f'{fname}.pdf', bbox_inches='tight', pad_inches=0.02); fig.savefig(VIS / f'{fname}.png', dpi=400, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    print('wrote', VIS / f'{fname}.pdf')


if __name__ == '__main__':
    d = collect()
    tables(d)
    chart(d, HELD, ['PSNR (dB), withheld slices', 'SSIM, withheld slices', 'LPIPS, withheld slices', 'FID, withheld slices'], 'heldout')
    chart(d, ['psnr_la', 'ssim_la', 'lpips_la', 'fid_la'], ['PSNR (dB), long-axis views', 'SSIM, long-axis views', 'LPIPS, long-axis views', 'FID, long-axis views'],
          'long_axis', skip=('linear',))


def per_subject():
    """Per-subject metrics of DMCVR, CaLID and ours (the same 100 validation subjects), and the paired differences
    ours - method with a bootstrap 95 % interval and the share of subjects on which ours is better."""
    keys = ['psnr_holdout', 'ssim_holdout', 'lpips_holdout', 'psnr_la', 'ssim_la', 'lpips_la']
    rows, L = [], ['', '## Paired comparison with our model (per subject)', '',
                   'Difference ours - method, mean [95 % bootstrap interval over subjects]; in brackets the share of subjects on which '
                   'ours is better (higher PSNR / SSIM, lower LPIPS).', '']
    rng = np.random.default_rng(0)
    for ho in HOS:
        dirs = {'ours': Path(f'runs/presentation_eval/val_{ho}/h2'), 'dmcvr': EVAL / f'dmcvr/val_ho-{ho}', 'calid': EVAL / f'calid/val_ho-{ho}'}
        tab = {}
        for m, d in dirs.items():
            for f in sorted(d.glob('*/log_eval.csv')):
                r = pd.read_csv(f).iloc[-1]
                tab.setdefault(m, {})[f.parent.name] = r
                rows.append(dict(method=m, holdout=ho, subject=f.parent.name, **{k: r[k] for k in keys if k in r}))
        L += [f'### {HNAME[ho]} slice given', '', '| against | ' + ' | '.join(keys) + ' |', '|---|' + '---|' * len(keys)]
        for m in ('dmcvr', 'calid'):
            ids = sorted(set(tab.get('ours', {})) & set(tab.get(m, {})))
            if not ids:
                continue
            cells = []
            for k in keys:
                dv = np.array([tab['ours'][s][k] - tab[m][s][k] for s in ids], float)
                bs = dv[rng.integers(0, len(dv), (2000, len(dv)))].mean(1)
                better = (dv < 0).mean() if k.startswith('lpips') else (dv > 0).mean()
                cells.append(f'{dv.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}] ({100 * better:.0f} %)')
            L.append(f'| {NAME[m]} (n = {len(ids)}) | ' + ' | '.join(cells) + ' |')
        L.append('')
    pd.DataFrame(rows).round(5).to_csv(RES / 'per_subject.csv', index=False)
    with open(RES / 'summary.md', 'a') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    per_subject()


def sensitivity():
    """The same evaluation with other preparations of the baselines' inputs: sensitivity.md."""
    S = EVAL / 'sensitivity'
    keys = ['psnr_holdout', 'ssim_holdout', 'lpips_holdout', 'fid_holdout', 'psnr_la', 'ssim_la', 'lpips_la', 'fid_la']
    def read(d):
        f = d / 'cohort_summary.csv'
        if not f.exists():
            return None
        t = pd.read_csv(f)
        return {r.metric: r['mean'] for _, r in t.iterrows()}
    L = ['# Sensitivity to the preparation of the inputs of DMCVR and CaLID', '',
         'The 111 px slices become 128 px either by padding (black border, acquired pixel size kept) or by bilinear resizing '
         '(outputs resized back); intensities either rescaled so that the LV blood pool is 0.5 (as in training) or left in the '
         "dataset's scale. Validation set, 100 subjects. The main results use padding + LV. Ours for reference.", '',
         '| slices given | method | size | intensity | ' + ' | '.join(keys) + ' |', '|---|---|---|---|' + '---|' * len(keys)]
    rows = []
    for ho in HOS:
        for m in ('dmcvr', 'calid'):
            variants = [('pad', 'lv', EVAL / m / f'val_ho-{ho}')]
            if ho == 'stride2':
                variants += [('pad', 'dataset', S / f'{m}_pad_dataset'), ('resize', 'lv', S / f'{m}_resize_lv'), ('resize', 'dataset', S / f'{m}_resize_dataset')]
            else:
                variants += [('resize', 'lv', S / f'{m}_resize_lv_{ho}')]
            for fit, inten, d in variants:
                r = read(d)
                if r is None:
                    continue
                L.append(f'| {HNAME[ho]} | {NAME[m]} | {fit} | {inten} | ' + ' | '.join(fmt(r.get(k), k) for k in keys) + ' |')
                rows.append(dict(holdout=ho, method=m, size=fit, intensity=inten, **{k: r.get(k) for k in keys}))
        r = json.load(open(f'assets/results/h2_val/heldout_{ho}.json')); c = P.cohort_of('val', ho)
        o = {k: r['ours'][k]['mean'] for k in keys if k in r['ours']}; o.update(fid_holdout=c.get('h2/fid_holdout'), fid_la=c.get('h2/fid_la'))
        L.append(f'| {HNAME[ho]} | **Ours** | -- | -- | ' + ' | '.join(fmt(o.get(k), k) for k in keys) + ' |')
    (RES / 'sensitivity.md').write_text('\n'.join(L) + '\n')
    pd.DataFrame(rows).round(4).to_csv(RES / 'sensitivity.csv', index=False)
    print('\n'.join(L))


if __name__ == '__main__':
    sensitivity()


if __name__ == '__main__' and (EVAL / 'dmcvr_s10').exists():
    d10 = collect(steps10=True)
    tables(d10, steps10=True)
