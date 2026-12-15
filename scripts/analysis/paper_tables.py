"""The comparison tables of the paper as LaTeX, generated from the results (best value per column in bold, second
best underlined): assets/results/generative_baselines/metrics_10steps.csv (all methods; DMCVR, CaLID and ours with 10
sampling steps), assets/results/timing_a6000/timing.json and the target fit of assets/results/h2_val.

    python scripts/analysis/paper_tables.py   ->   assets/results/paper_tables.tex
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

RES = Path('assets/results')
HOS = ['stride2', 'stride3', 'stride4']
HNAME = {'stride2': 'every 2nd', 'stride3': 'every 3rd', 'stride4': 'every 4th'}
CITE = {'linear': 'Linear', 'siren': r'SIREN~\cite{sitzmann2020siren}', 'gauss_pou': r'Gaussian fitting~\cite{dannecker2026svr}',
        'metalearn': r'Meta-learned init.~\cite{nichol2018reptile}', 'feat_grid_cohort': 'Cohort feature grid', 'dmcvr': r'DMCVR~\cite{dmcvr}',
        'calid': r'CaLID~\cite{calid}', 'ours': r'\textbf{Ours}'}
PLAIN = {'linear': 'Linear interpolation', 'siren': 'SIREN', 'gauss_pou': 'Gaussian fitting', 'metalearn': 'Meta-learned init.',
         'feat_grid_cohort': 'Cohort feature grid', 'dmcvr': 'DMCVR', 'calid': 'CaLID', 'ours': r'\textbf{Ours}'}
ORDER = ['linear', 'siren', 'gauss_pou', 'metalearn', 'feat_grid_cohort', 'dmcvr', 'calid', 'ours']
LOWER = ('lpips', 'fid', 'time')


def num(v, k):
    if v is None or pd.isna(v):
        return '--'
    return f'{v:.1f}' if k.startswith('fid') else (f'{v:.2f}' if k.startswith('psnr') else f'{v:.3f}')


def marks(d, keys):
    """{(method, key): formatted cell} with the best value of every column in bold and the second best underlined."""
    out = {}
    for k in keys:
        v = {m: float(r[k]) for m, r in d.items() if k in r and not pd.isna(r[k])}
        rk = sorted(v, key=lambda m: v[m] if k.startswith(LOWER) else -v[m])
        txt = {m: num(v[m], k) for m in v}
        best = [m for m in v if txt[m] == txt[rk[0]]]
        second = [m for m in v if m not in best and len(rk) > len(best) and txt[m] == txt[[q for q in rk if q not in best][0]]]
        for m in d:
            c = txt.get(m, '--')
            out[m, k] = rf'\textbf{{{c}}}' if m in best else (rf'\underline{{{c}}}' if m in second else c)
    return out


def main():
    d = pd.read_csv(RES / 'generative_baselines/metrics_10steps.csv')
    tm = json.load(open(RES / 'timing_a6000/timing.json'))
    by = {h: {r.method: r for _, r in d[d.holdout == h].iterrows()} for h in HOS}
    fin = {m: v['seconds'][-1] for m, v in tm['curves'].items()}
    s10 = tm.get('steps10', {})
    times = dict(siren=fin['siren'], gauss_pou=fin['gauss_pou'], metalearn=fin['metalearn'], feat_grid_cohort=fin['feat_grid_cohort'],
                 dmcvr=s10.get('dmcvr'), calid=s10.get('calid'), ours=s10.get('ours'), linear=s10.get('linear'))
    tfmt = lambda v: '--' if v is None else (f'{v:.0f}\\,s' if v >= 10 else (f'{v:.1f}\\,s' if v >= 0.95 else (f'{v:.2f}\\,s' if v >= 0.01 else '$<$\\,0.01\\,s')))
    L = []
    # ---- Table 1
    keys = ['psnr_holdout', 'ssim_holdout', 'lpips_holdout', 'fid_holdout']
    mk = marks(by['stride2'], keys)
    tv = {m: times[m] for m in ORDER if times.get(m) is not None and m != 'linear'}
    tb = min(tv, key=tv.get); ts_ = sorted(tv, key=tv.get)[1]
    comp = {'linear': 'none', 'dmcvr': 'none', 'calid': 'none'}
    grp = {'linear': 'Interpolation', 'siren': 'Per-subject', 'metalearn': 'Population INR', 'dmcvr': 'Generative'}
    L += [r'%% ---- Table: held-out slices (tab:main_results)', r'\begin{tabular}{llcccccc}', r'\toprule',
          r'& Method & Compression & PSNR $\uparrow$ & SSIM $\uparrow$ & LPIPS $\downarrow$ & FID $\downarrow$ & Time $\downarrow$ \\']
    for m in ORDER:
        if m in grp:
            L.append(r'\midrule')
        t = tfmt(times.get(m))
        t = rf'\textbf{{{t}}}' if m == tb else (rf'\underline{{{t}}}' if m == ts_ else t)
        L.append(f"{grp.get(m, ''):14s} & {CITE[m]} & {comp.get(m, chr(49) + chr(50) + chr(92) + ',' + chr(92) + '%')} & " + ' & '.join(mk[m, k] for k in keys) + f' & {t} \\\\')
    L += [r'\bottomrule', r'\end{tabular}', '']
    # ---- Table: long-axis views, every 2nd slice
    keys = ['psnr_la_2ch', 'psnr_la_3ch', 'psnr_la_4ch', 'psnr_la', 'ssim_la', 'lpips_la', 'fid_la']
    dd = {m: r for m, r in by['stride2'].items() if m != 'linear'}
    mk = marks(dd, keys)
    L += [r'%% ---- Table: long-axis views (tab:lax)', r'\begin{tabular}{lccccccc}', r'\toprule', r'& \multicolumn{4}{c}{PSNR $\uparrow$} & & & \\', r'\cmidrule(lr){2-5}',
          r'Method & 2-chamber & 3-chamber & 4-chamber & all & SSIM $\uparrow$ & LPIPS $\downarrow$ & FID $\downarrow$ \\', r'\midrule']
    for m in ORDER[1:]:
        L.append(f'{CITE[m]} & ' + ' & '.join(mk[m, k] for k in keys) + r' \\')
    t = json.load(open(RES / 'h2_val/heldout_stride2.json'))['target_fit']; c = json.load(open(RES / 'h2_val/heldout_stride2_cohort.json'))
    tf = [num(t[k]['mean'], k) for k in keys[:-1]] + [num(c['target_fit/fid_la'], 'fid')]
    L += [r'\midrule', r'{\color{gray}Target fit (Appendix~\ref{app:targets})} & ' + ' & '.join(rf'{{\color{{gray}}{v}}}' for v in tf) + r' \\', r'\bottomrule', r'\end{tabular}', '']
    # ---- Appendix: all protocols, SAX and long-axis views
    sk = ['psnr_holdout', 'ssim_holdout', 'lpips_holdout', 'fid_holdout']; lk = ['psnr_la_2ch', 'psnr_la_3ch', 'psnr_la_4ch', 'psnr_la', 'ssim_la', 'lpips_la', 'fid_la']
    L += [r'%% ---- Appendix table: every 2nd / 3rd / 4th slice, withheld SAX slices and long-axis views (tab:sparsity_full)',
          r'\begin{tabular}{llcccc@{\hskip 12pt}ccccccc}', r'\toprule',
          r'& & \multicolumn{4}{c}{Withheld SAX slices} & \multicolumn{7}{c}{Long-axis views} \\', r'\cmidrule(lr){3-6}\cmidrule(lr){7-13}',
          r'& & & & & & \multicolumn{4}{c}{PSNR $\uparrow$} & & & \\', r'\cmidrule(lr){7-10}',
          r'Given & Method & PSNR $\uparrow$ & SSIM $\uparrow$ & LPIPS $\downarrow$ & FID $\downarrow$ & 2ch & 3ch & 4ch & all & SSIM $\uparrow$ & LPIPS $\downarrow$ & FID $\downarrow$ \\']
    for h in HOS:
        L.append(r'\midrule')
        a = marks(by[h], sk); b = marks({m: r for m, r in by[h].items() if m != 'linear'}, lk)
        for j, m in enumerate(ORDER):
            la = ' & '.join(b[m, k] for k in lk) if m != 'linear' else ' & '.join(['--'] * len(lk))
            L.append(f"{HNAME[h] if j == 0 else '':9s} & {PLAIN[m]} & " + ' & '.join(a[m, k] for k in sk) + ' & ' + la + r' \\')
    L += [r'\bottomrule', r'\end{tabular}', '']
    (RES / 'paper_tables.tex').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
