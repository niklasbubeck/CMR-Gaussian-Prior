"""Results tables and charts of the presentation (aggregate numbers only, no image content).

  collect   runs/presentation_eval/test_<protocol>/<method>/<subject>/log_eval.csv (scripts/eval/heldout_world.py)
            -> assets/results/h2_test/heldout_<protocol>.json (mean, std, 95 % bootstrap interval over subjects, and
            the paired difference to linear interpolation), heldout_<protocol>_subjects.csv (anonymous rows),
            slices_sweep.json, summary.md
  charts    assets/results/** -> assets/visuals/*.png / .svg

    python scripts/analysis/presentation_charts.py            # both
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# TUM corporate design (presentation palette): TUM Blue for our method, grey for the baselines, light grey for
# references; secondary colours (dark blue, green, orange, light blue) tell the baselines apart in line charts
OURS, BASE, GREY, LIGHT, INK = '#0065BD', '#808080', '#808080', '#CCCCCC', '#333333'
plt.rcParams.update({'font.family': ['Liberation Sans', 'DejaVu Sans'], 'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': GREY, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
                     'axes.titlesize': 13, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
                     'svg.fonttype': 'none', 'figure.facecolor': 'white'})
EVAL = Path('runs/presentation_eval')
RES = Path('assets/results')
VIS = Path('assets/visuals')
RUN = 'h2'
MAINSET, BASESET, SPLIT = 'h2_val', 'baselines_val', 'val'      # as in paper_charts.py (set by final_results.py)


def boot(x, n=2000, seed=0):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    r = np.random.default_rng(seed)
    m = x[r.integers(0, len(x), (n, len(x)))].mean(1)
    return dict(mean=float(x.mean()), std=float(x.std()), ci95=[float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))],
                n=int(len(x)))


def read(protocol, split='test'):
    d = EVAL / f'{split}_{protocol}'
    out = {}
    for m in (RUN, 'target_fit'):
        rows = []
        for f in sorted((d / m).glob('*/log_eval.csv')):
            r = pd.read_csv(f).iloc[-1].to_dict(); r['subject'] = f.parent.name
            rows.append(r)
        if rows:
            out[m] = pd.DataFrame(rows).set_index('subject')
    return out


def collect():
    for split in ('test', 'val'):
        collect_split(split)


def collect_split(split):
    o = RES / f'h2_{split}'
    o.mkdir(parents=True, exist_ok=True)
    sweep, lines = {}, [f'# {RUN} on the {split} split (one sample per subject, 50 Euler steps, lambda_PG = 0)', '']
    for d in sorted(EVAL.glob(f'{split}_*')):
        if not d.is_dir():
            continue
        prot = d.name[len(split) + 1:]
        t = read(prot, split)
        if RUN not in t:
            continue
        a, tf = t[RUN], t.get('target_fit')
        res = dict(protocol=prot, step=int(a['step'].iloc[0]), subjects=int(len(a)), ours={}, linear={}, target_fit={},
                   ours_minus_linear={})
        for c in a.columns:
            if c in ('step', 'psnr_vs_target') or c.endswith('_linear'):
                continue
            res['ours'][c] = boot(a[c])
            if tf is not None and c in tf:
                res['target_fit'][c] = boot(tf.loc[a.index, c])
        for c in [c for c in a.columns if c.endswith('_linear')]:
            base = c[:-7]
            res['linear'][base] = boot(a[c])
            res['ours_minus_linear'][base] = boot(a[base] - a[c])
        json.dump(res, open(o / f'heldout_{prot}.json', 'w'), indent=1)
        a.reset_index(drop=True).drop(columns=['step']).to_csv(o / f'heldout_{prot}_subjects.csv', index=False)
        fid = d / 'summary.json'
        if fid.exists():
            json.dump(json.load(open(fid)), open(o / f'heldout_{prot}_cohort.json', 'w'), indent=1)
        if prot.startswith('keep'):
            sweep[int(prot[4:])] = res
        g = lambda k, s: f"{res[s][k]['mean']:.3f}" if k in res[s] else '-'
        lines += [f'## {prot}: {res["subjects"]} subjects, checkpoint step {res["step"]}', '',
                  '| | PSNR input | PSNR held-out | SSIM held-out | LPIPS held-out | PSNR LAX | SSIM LAX |', '|---|---|---|---|---|---|---|',
                  f"| linear interpolation | - | {g('psnr_holdout', 'linear')} | {g('ssim_holdout', 'linear')} | {g('lpips_holdout', 'linear')} | - | - |",
                  f"| ours ({RUN}) | {g('psnr', 'ours')} | {g('psnr_holdout', 'ours')} | {g('ssim_holdout', 'ours')} | {g('lpips_holdout', 'ours')} | {g('psnr_la', 'ours')} | {g('ssim_la', 'ours')} |",
                  f"| per-subject fit (saw every SAX slice) | {g('psnr', 'target_fit')} | {g('psnr_holdout', 'target_fit')} | {g('ssim_holdout', 'target_fit')} | {g('lpips_holdout', 'target_fit')} | {g('psnr_la', 'target_fit')} | {g('ssim_la', 'target_fit')} |", '']
    if sweep:
        json.dump({str(k): sweep[k] for k in sorted(sweep)}, open(o / 'slices_sweep.json', 'w'), indent=1)
    (o / 'summary.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


BASELINE_ROOT = Path('/path/to/compression_results')


LEARNED_ROOT = None     # the fine-tunes of the learned baselines where they are not in BASELINE_ROOT (final_results.py: the test split)


def baseline_dirs(method, C, ho, split=None, cohort='10k'):
    """The evaluation folders (read-only) of a baseline of the compression study: [(checkpoint step or -1, dir)]."""
    split = split or SPLIT
    if method in ('metalearn', 'feat_grid_cohort'):
        d = (LEARNED_ROOT / method / f'compr_{C}' if LEARNED_ROOT is not None else
             BASELINE_ROOT / method / f'compr_{C}' / f'{cohort}_c{C}' / 'finetune_single' / f'compr_{C}')
        return sorted((int(x.name.rsplit('_s', 1)[1]), x) for x in d.glob(f'{split}_ho-{ho}_s*'))
    name = f'{split}_c{C}_ho-{ho}' if method == 'siren' else f'{split}_ho-{ho}'
    d = BASELINE_ROOT / 'single_subject' / method / f'compr_{C}' / name
    return [(-1, d)] if d.exists() else []


def collect_baselines():
    """Final metrics (cohort_summary.csv: PSNR / SSIM / LPIPS means over subjects, FID / KID pooled) and the curves
    against the optimisation step (metrics.csv) of every baseline, the last cohort checkpoint; plus the post-hoc
    fit from the prior (runs/presentation_eval/posthoc) in the same format."""
    o = RES / BASESET
    o.mkdir(parents=True, exist_ok=True)
    final, curves = [], []

    def add(method, C, ho, ckpt, d):
        cs, ms = d / 'cohort_summary.csv', d / 'metrics.csv'
        if not cs.exists():
            return
        t = pd.read_csv(cs)
        row = dict(method=method, C=C, holdout=ho, ckpt=ckpt, n=int(t.n.max()))
        for _, r in t.iterrows():
            row[r.metric] = r['mean']
            if r.statistic == 'over subjects':
                row[r.metric + '_std'] = r['std']
        final.append(row)
        if ms.exists():
            m = pd.read_csv(ms)
            keep = ['step', 'n_subjects'] + [c for c in m.columns if c.endswith('_mean')]
            m = m[keep].rename(columns={c: c[:-5] for c in keep if c.endswith('_mean')})
            m.insert(0, 'holdout', ho); m.insert(0, 'C', C); m.insert(0, 'method', method)
            curves.append(m)

    for method in ('gauss_pou', 'gauss_pou_randinit', 'siren', 'metalearn', 'feat_grid_cohort'):
        for C in (3, 12, 50):
            for ho in ('stride2', 'stride3', 'stride4'):
                ds_ = baseline_dirs(method, C, ho)
                if ds_:
                    add(method, C, ho, *ds_[-1])
    # the post-hoc fits from the prior: started from the 50-step sample (posthoc) and the 5-step sample (posthoc5)
    for folder, method in (('posthoc', 'h2_posthoc'), ('posthoc5', 'h2_posthoc5')):
        for d in sorted((EVAL / folder / 'compr_12').glob(f'{SPLIT}_ho-*')):
            if not (d / 'metrics.csv').exists() or len(list(d.glob('*/DONE'))) != pd.read_csv(d / 'cohort_summary.csv').n.max():
                import argparse as _ap
                from cardiac_eval import cohort as _cohort                 # (re)aggregate over every finished subject
                _cohort.aggregate(d, sorted(q.parent.name for q in d.glob('*/DONE')),
                                  _ap.Namespace(metrics='psnr,ssim,lpips', steps=10000, kid_subsets=100, kid_subset_size=1000, seed=0), method)
            add(method, 12, d.name[len(SPLIT) + 4:], -1, d)
    pd.DataFrame(final).round(5).to_csv(o / 'baselines_metrics.csv', index=False)
    pd.concat(curves).round(5).to_csv(o / 'baselines_curves.csv', index=False)
    print('wrote', o / 'baselines_metrics.csv', len(final), 'rows;', o / 'baselines_curves.csv')


def save(fig, name):
    VIS.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'svg'):
        fig.savefig(VIS / f'{name}.{ext}', dpi=220, bbox_inches='tight')
    plt.close(fig)
    print('wrote', VIS / f'{name}.png')


def hbar(ax, labels, vals, colors, fmt='{:.2f}', xlim=None, ci=None):
    y = np.arange(len(labels))[::-1]
    ax.barh(y, vals, color=colors, height=0.62)
    if ci is not None:
        for yy, c in zip(y, ci):
            if c:
                ax.plot(c, [yy, yy], color=INK, lw=1.4)
    for yy, v in zip(y, vals):
        ax.text(v, yy, ' ' + fmt.format(v), va='center', ha='left', fontsize=12, color=INK, weight='bold')
    ax.set_yticks(y); ax.set_yticklabels(labels)
    ax.tick_params(length=0); ax.spines['left'].set_visible(False)
    if xlim:
        ax.set_xlim(*xlim)




METRICS4 = [('psnr', 'PSNR (dB)', 'higher is better', '{:.1f}'), ('ssim', 'SSIM', 'higher is better', '{:.3f}'),
            ('lpips', 'LPIPS', 'lower is better', '{:.3f}'), ('fid', 'FID', 'lower is better', '{:.0f}')]
MCOL = {'gauss_pou': '#003359', 'siren': '#A2AD00', 'feat_grid_cohort': '#E37222', 'metalearn': '#64A0C8'}
MLAB = {'gauss_pou': 'Per-subject Gaussian fitting', 'siren': 'Per-subject SIREN', 'feat_grid_cohort': 'Cohort feature grid (10k)',
        'metalearn': 'Meta-learned initialisation (10k)'}
MORDER = ['gauss_pou', 'siren', 'feat_grid_cohort', 'metalearn']


def cohort_of(split, prot):
    f = RES / f'h2_{split}/heldout_{prot}_cohort.json'
    return json.load(open(f)) if f.exists() else {}


def chart_main():
    """Test split, every other slice withheld: ours against linear interpolation and the per-subject fit that saw the
    slice, on PSNR / SSIM / LPIPS / FID."""
    f = RES / 'h2_test/heldout_every2.json'
    if not f.exists():
        return
    r = json.load(open(f)); c = cohort_of('test', 'every2')
    fig, axs = plt.subplots(1, 4, figsize=(16.5, 3.2))
    labels = ['Linear interpolation', 'Ours (never saw the slice)', 'Per-subject fit (saw the slice)']
    for ax, (k, name, sense, fmt) in zip(axs, METRICS4):
        if k == 'fid':
            if 'h2/fid_holdout' not in c:
                ax.axis('off'); continue
            vals = [c['linear/fid_holdout'], c['h2/fid_holdout'], c['target_fit/fid_holdout']]; cis = None
        else:
            kk = f'{k}_holdout'
            vals = [r['linear'][kk]['mean'], r['ours'][kk]['mean'], r['target_fit'][kk]['mean']]
            cis = [r['linear'][kk]['ci95'], r['ours'][kk]['ci95'], r['target_fit'][kk]['ci95']]
        hbar(ax, labels, vals, [BASE, OURS, LIGHT], fmt, ci=cis)
        ax.set_title(f'{name}, {sense}'); ax.set_xlim(0, max(vals) * 1.25)
        if ax is not axs[0]:
            ax.set_yticklabels([])
    fig.suptitle(f'Withheld short-axis slices, {r["subjects"]} test subjects (every other slice withheld)', x=0.01, ha='left',
                 fontsize=14, weight='bold', y=1.08)
    save(fig, 'heldout_main')



INR_SWEEP = EVAL / 'inr_sweep'
SWEEP_METHODS = {'gauss_pou': 'gauss_pou', 'siren': 'siren', 'metalearn': 'metalearn'}


def collect_sweep_baselines():
    """The baselines run for the number-of-input-slices sweep (runs/presentation_eval/inr_sweep: per-subject Gaussian
    fitting, SIREN and the meta-learned initialisation at convergence, keep<N> protocols, test subjects) and ours on
    the same subjects -> assets/results/h2_test/slices_sweep_baselines.csv."""
    rows = []
    for m in SWEEP_METHODS:
        for d in sorted((INR_SWEEP / m).glob('compr_*/test_keep*')):
            N = int(d.name[9:])
            subj = {f.parent.name: pd.read_csv(f).iloc[-1] for f in d.glob('*/log_eval.csv') if (f.parent / 'DONE').exists()}
            if not subj:
                continue
            ours = {}
            for sid in subj:
                f = EVAL / f'test_keep{N}' / RUN / sid / 'log_eval.csv'
                if f.exists():
                    ours[sid] = pd.read_csv(f).iloc[-1]
            common = sorted(set(subj) & set(ours))
            for name, src in ((m, subj), ('ours', ours)):
                t = pd.DataFrame([src[s] for s in common])
                r = dict(method=name, paired_with=m, n_input=N, subjects=len(common))
                for k in ('psnr', 'ssim', 'lpips', 'psnr_holdout', 'ssim_holdout', 'lpips_holdout', 'psnr_la', 'ssim_la', 'lpips_la'):
                    if k in t:
                        r[k] = float(t[k].mean()); r[k + '_sem'] = float(t[k].std() / np.sqrt(len(t)))
                rows.append(r)
    if rows:
        pd.DataFrame(rows).round(5).to_csv(RES / 'h2_test/slices_sweep_baselines.csv', index=False)
        print('wrote', RES / 'h2_test/slices_sweep_baselines.csv', len(rows), 'rows')


def chart_sweep():
    """Quality against the number of input slices. Ours: the test sweep with N = 2 ... 8 slices spread evenly over
    the stack. Baselines: the validation protocols they were run with (every 2nd / 3rd / 4th slice given, placed at
    their mean number of input slices), at convergence."""
    f, g, h = RES / 'h2_test/slices_sweep.json', RES / 'baselines_val/baselines_metrics.csv', RES / 'h2_val/protocol_inputs.json'
    if not (f.exists() and g.exists() and h.exists()):
        return
    s = json.load(open(f)); b = pd.read_csv(g); b = b[b.C == 12]; pin = json.load(open(h))
    ks = sorted(int(k) for k in s)
    hos = ['stride4', 'stride3', 'stride2']
    xb = [pin[ho]['mean_input_slices'] for ho in hos]
    panels = [('psnr_holdout', 'Withheld slices: PSNR (dB)\n(higher is better)'), ('ssim_holdout', 'Withheld slices: SSIM\n(higher is better)'),
              ('lpips_holdout', 'Withheld slices: LPIPS\n(lower is better)'), ('psnr_la', 'Long-axis views (never given): PSNR (dB)\n(higher is better)')]
    fig, axs = plt.subplots(1, 4, figsize=(18.5, 4.4))
    for ax, (k, title) in zip(axs, panels):
        for m_ in MORDER:
            v = [float(b[(b.method == m_) & (b.holdout == ho)][k].iloc[0]) for ho in hos]
            ax.plot(xb, v, color=MCOL[m_], lw=1.8, marker='o', ms=6, mec='white', mew=1.2, label=MLAB[m_].replace(' (10k)', ''))
        ax.plot(ks, [s[str(n)]['ours'][k]['mean'] for n in ks], color=OURS, lw=2.8, marker='o', ms=7, mec='white', mew=1.3,
                label='Ours (no fitting)')
        ax.set_xticks(ks); ax.set_xlabel('number of input slices')
        ax.set_title(title, fontsize=12); ax.grid(axis='y', color=LIGHT, lw=0.8); ax.set_axisbelow(True)
    h_, l_ = axs[0].get_legend_handles_labels()
    fig.legend(h_[::-1], l_[::-1], loc='lower center', ncol=5, frameon=False, fontsize=11, bbox_to_anchor=(0.5, -0.09))
    fig.suptitle('One model for any number of input slices (ours: test subjects). Baselines at convergence with every 4th / 3rd / 2nd slice '
                 f'given (on average {xb[0]:.1f} / {xb[1]:.1f} / {xb[2]:.1f} input slices; validation subjects)', x=0.01, ha='left',
                 fontsize=13, weight='bold', y=1.04)
    fig.tight_layout(w_pad=2)
    save(fig, 'slices_sweep')


def chart_time_quality():
    time_quality('time_quality', 'log')
    time_quality('time_quality_linear', 'linear', 50.0)
    time_quality('time_quality_linear_zoom', 'linear', 5.0)


def time_quality(name, xscale='log', xmax=80.0):
    """Quality against time per subject (val split, every other slice withheld), on the withheld slices (top row) and
    the input slices (bottom row): the baselines along their optimisation, our sampler at 1 ... 50 steps, and the
    post-hoc fit started from our 5-step sample (from the 50-step sample while that run does not exist)."""
    f, g, h = RES / 'baselines_val/baselines_curves.csv', RES / 'h2_val/steps_sweep.json', RES / 'h2_test/timing.json'
    if not (f.exists() and g.exists() and h.exists()):
        return
    c = pd.read_csv(f); c = c[(c.C == 12) & (c.holdout == 'stride2')]
    sw = json.load(open(g))['steps']; tm = json.load(open(h))['time_s']
    ts = np.array(sorted(int(s) for s in tm)); tv = np.array([tm[str(s)] for s in ts])
    b_, a_ = np.polyfit(ts, tv, 1)                                          # seconds = a + b x steps
    log = xscale == 'log'
    steps = [s_ for s_ in sorted(int(s) for s in sw) if log or s_ > 1]     # linear axis: without the 1-step sample (a spike at 0)
    t_ours = [tm.get(str(s), a_ + b_ * s) for s in steps]
    ph_method, ph_steps = ('h2_posthoc5', 5) if 'h2_posthoc5' in set(c.method) else ('h2_posthoc', 50)
    metrics = [('psnr', 'PSNR (dB), higher is better'), ('ssim', 'SSIM, higher is better'), ('lpips', 'LPIPS, lower is better')]
    sets = [('_holdout', 'Withheld slices'), ('', 'Input slices (seen)')]
    fig, axs = plt.subplots(2, 3, figsize=(18.5, 9.2))
    for r, (suffix, set_name) in enumerate(sets):
        for ax, (mk, mname) in zip(axs[r], metrics):
            k = mk + suffix
            for m in MORDER:
                t = c[(c.method == m) & ((c.step > 0) | (not log))].sort_values('step')
                ax.plot(t.train_seconds, t[k], color=MCOL[m], lw=1.8, marker='o', ms=3.5, label=MLAB[m].replace(' (10k)', ''))
            ph = c[c.method == ph_method].sort_values('step')
            if len(ph):                                                     # fit time without the one-off warm-up
                st = ph.step.to_numpy(float); sec = ph.train_seconds.to_numpy(float)
                rate = (sec[-1] - sec[st == 8][0]) / (st[-1] - 8)
                ax.plot(tm[str(ph_steps)] + rate * st, ph[k].to_numpy(), color=OURS, lw=1.8, ls='--',
                        label=f'Ours ({ph_steps} steps) + Gaussian fitting (post-hoc)')
            ax.plot(t_ours, [sw[str(s)][k] for s in steps], color=OURS, lw=2.8, marker='o', ms=8, mec='white', mew=1.4, label='Ours (sampling only)')
            if log or xmax <= 5:
                for s_, x in zip(steps, t_ours):
                    if s_ in (1, 5, 50):
                        ax.annotate(f'{s_} step' + ('' if s_ == 1 else 's'), (x, sw[str(s_)][k]), textcoords='offset points',
                                    xytext=(0 if log else 14, 9 if mk != 'lpips' else -16), ha='center', fontsize=10, color=OURS)
            if log:
                ax.set_xscale('log'); ax.set_xlim(0.02, xmax)
                ax.set_xticks([0.03, 0.1, 0.3, 1, 3, 10, 30]); ax.set_xticklabels(['0.03', '0.1', '0.3', '1', '3', '10', '30']); ax.minorticks_off()
            else:
                ax.set_xlim(-0.02 * xmax, xmax)
            if r == 1:
                ax.set_xlabel('seconds per subject' + (' (log scale)' if log else ''))
            ax.set_title(f'{set_name}: {mname}', fontsize=12)
            ax.grid(axis='y', color=LIGHT, lw=0.8); ax.set_axisbelow(True)
    h_, l_ = axs[0, 0].get_legend_handles_labels()
    fig.legend(h_[::-1], l_[::-1], loc='lower center', ncol=6, frameon=False, fontsize=11, bbox_to_anchor=(0.5, -0.035))
    fig.suptitle('Quality against time per subject: 100 validation subjects, every other slice withheld. Baselines: along their optimisation '
                 f'(A40). Ours: {steps[0]} to 50 sampling steps (RTX A6000).', x=0.01, ha='left', fontsize=13, weight='bold', y=1.0)
    fig.tight_layout(w_pad=2, h_pad=1.5, rect=(0, 0, 1, 0.98))
    save(fig, name)


def baseline_metrics():
    f = RES / BASESET / 'baselines_metrics.csv'
    return pd.read_csv(f) if f.exists() else None


def ours_val(ho, k):
    """Ours on the val split: (mean, linear mean) of metric k on the withheld slices."""
    r = json.load(open(RES / MAINSET / f'heldout_{ho}.json')); c = cohort_of(SPLIT, ho)
    if k == 'fid':
        return c.get(f'{RUN}/fid_holdout'), c.get('linear/fid_holdout')
    return r['ours'][f'{k}_holdout']['mean'], r['linear'][f'{k}_holdout']['mean']


def chart_baselines():
    """Val split, every other slice withheld, compression 12 % (the size of K = 1024): every baseline at convergence
    against ours, on PSNR / SSIM / LPIPS / FID of the withheld slices; and the time per subject."""
    b = baseline_metrics()
    if b is None or not (RES / 'h2_val/heldout_stride2.json').exists():
        return
    b = b[(b.C == 12) & (b.holdout == 'stride2')].set_index('method')
    t = json.load(open(RES / 'h2_test/timing.json')) if (RES / 'h2_test/timing.json').exists() else None
    labels = ['Linear interpolation'] + [MLAB[m] for m in MORDER] + ['Ours (no test-time optimisation)']
    cols = [LIGHT] + [BASE] * len(MORDER) + [OURS]
    fig, axs = plt.subplots(1, 5, figsize=(21, 3.9))
    for ax, (k, name, sense, fmt) in zip(axs, METRICS4):
        o, lin = ours_val('stride2', k)
        if o is None:
            ax.axis('off'); continue
        vals = [lin] + [b.loc[m, f'{k}_holdout'] for m in MORDER] + [o]
        hbar(ax, labels, vals, cols, fmt)
        ax.set_title(f'{name}, {sense}'); ax.set_xlim(0, max(vals) * 1.22)
        if ax is not axs[0]:
            ax.set_yticklabels([])
    ax = axs[4]
    secs = [b.loc[m, 'train_seconds'] for m in MORDER] + [t['time_s']['50'] if t else np.nan]
    y = np.arange(len(labels))[::-1][1:]
    ax.barh(y, secs, color=cols[1:], height=0.62)
    for yy, v in zip(y, secs):
        ax.text(v * 1.12, yy, f'{v:.0f} s' if v >= 10 else f'{v:.1f} s', va='center', fontsize=12, color=INK, weight='bold')
    ax.set_xscale('log'); ax.set_xlim(0.5, 300); ax.set_ylim(-0.6, len(labels) - 0.4); ax.set_yticks([]); ax.spines['left'].set_visible(False)
    ax.set_xticks([1, 10, 100]); ax.set_xticklabels(['1', '10', '100']); ax.minorticks_off()
    ax.set_title('Seconds per subject (log)')
    fig.suptitle('Withheld short-axis slices, 100 validation subjects, every other slice withheld; baselines optimised to convergence '
                 'on the input slices (same size as 1024 Gaussians)', x=0.01, ha='left', fontsize=13, weight='bold', y=1.06)
    fig.tight_layout(w_pad=1.5)
    save(fig, 'baselines_heldout')


def chart_baselines_sparsity():
    b = baseline_metrics()
    if b is None or not (RES / 'h2_val/heldout_stride4.json').exists():
        return
    b = b[b.C == 12]
    hos = ['stride2', 'stride3', 'stride4']; x = np.arange(3)
    fig, axs = plt.subplots(1, 4, figsize=(19, 4.3))
    for ax, (k, name, sense, fmt) in zip(axs, METRICS4):
        ov = [ours_val(h, k) for h in hos]
        if ov[0][0] is None:
            ax.axis('off'); continue
        series = [('Ours', [v[0] for v in ov], OURS, '-', 2.8), ('Linear interpolation', [v[1] for v in ov], GREY, '--', 1.8)]
        for m in MORDER:
            series.append((MLAB[m], [float(b[(b.method == m) & (b.holdout == h)][f'{k}_holdout'].iloc[0]) for h in hos], MCOL[m], '-', 1.8))
        for lab, v, col, ls, lw in series:
            ax.plot(x, v, color=col, ls=ls, lw=lw, marker='o', ms=6, mec='white', mew=1.2, label=lab)
        ax.set_xticks(x); ax.set_xticklabels(['every 2nd\n(20 mm apart)', 'every 3rd\n(30 mm)', 'every 4th\n(40 mm)'])
        ax.set_title(f'{name} ({sense})', fontsize=12); ax.grid(axis='y', color=LIGHT, lw=0.8); ax.set_axisbelow(True)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=6, frameon=False, fontsize=11, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle('Fewer input slices: withheld short-axis slices, 100 validation subjects (input slices given: every 2nd, 3rd, 4th)',
                 x=0.01, ha='left', fontsize=13, weight='bold', y=1.03)
    fig.tight_layout(w_pad=2)
    save(fig, 'baselines_sparsity')


def chart_posthoc():
    """Optimisation curves on the val split (every other slice withheld): the baselines from their own initialisation
    and the same Gaussian fitter started from the prior's sample."""
    f = RES / 'baselines_val/baselines_curves.csv'
    if not f.exists():
        return
    c = pd.read_csv(f)
    c = c[(c.C == 12) & (c.holdout == 'stride2')]
    if 'h2_posthoc' not in set(c.method):
        return
    xs = lambda s_: np.where(s_ <= 0, 0.5, s_)                           # step 0 drawn at 0.5 on the log axis
    panels = [('psnr', 'Input slices: PSNR (dB)'), ('psnr_holdout', 'Withheld slices: PSNR (dB)'), ('ssim_holdout', 'Withheld slices: SSIM'),
              ('lpips_holdout', 'Withheld slices: LPIPS (lower is better)'), ('psnr_la', 'Long-axis views: PSNR (dB)')]
    fig, axs = plt.subplots(1, 5, figsize=(23, 4.4))
    n_ph = int(c[c.method == 'h2_posthoc'].n_subjects.max())
    for ax, (k, title) in zip(axs, panels):
        for m in MORDER + ['h2_posthoc']:
            t = c[c.method == m].sort_values('step')
            t = t[t.n_subjects >= 0.9 * t.n_subjects.max()]
            col, lw, lab = (OURS, 2.8, 'Ours, then the same Gaussian fitting') if m == 'h2_posthoc' else (MCOL[m], 1.8, MLAB[m])
            ax.plot(xs(t.step.values), t[k].values, color=col, lw=lw, label=lab)
            if m == 'h2_posthoc':
                ax.plot([0.5], [t[k].values[0]], marker='o', ms=9, color=OURS, mec='white', mew=1.5)
        ax.set_xscale('log'); ax.set_xlim(0.4, 12000)
        ax.set_xticks([0.5, 1, 10, 100, 1000, 10000]); ax.set_xticklabels(['0', '1', '10', '100', '1k', '10k']); ax.minorticks_off()
        ax.set_xlabel('optimisation steps on the input slices'); ax.set_title(title, fontsize=12)
        ax.grid(axis='y', color=LIGHT, lw=0.8); ax.set_axisbelow(True)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=5, frameon=False, fontsize=11, bbox_to_anchor=(0.5, -0.09))
    fig.suptitle(f'Post-hoc fitting: 10,000 optimisation steps on the input slices, validation subjects (ours: {n_ph}; baselines: 100), '
                 'every other slice withheld. Dot: our sample before any fitting.', x=0.01, ha='left', fontsize=13, weight='bold', y=1.03)
    fig.tight_layout(w_pad=2)
    save(fig, 'posthoc_fit')



def chart_lax():
    """Long-axis views that no method received (val split, every other SAX slice given): every baseline at
    convergence against ours on PSNR / SSIM / LPIPS / FID."""
    b = baseline_metrics()
    f = RES / 'h2_val/heldout_stride2.json'
    if b is None or not f.exists():
        return
    b = b[(b.C == 12) & (b.holdout == 'stride2')].set_index('method')
    r = json.load(open(f)); c = cohort_of('val', 'stride2')
    labels = [MLAB[m] for m in MORDER] + ['Ours (no test-time optimisation)']
    cols = [BASE] * len(MORDER) + [OURS]
    fig, axs = plt.subplots(1, 4, figsize=(17, 3.5))
    for ax, (k, name, sense, fmt) in zip(axs, METRICS4):
        o = c.get('h2/fid_la') if k == 'fid' else r['ours'][f'{k}_la']['mean']
        vals = [b.loc[m, f'{k}_la'] for m in MORDER] + [o]
        hbar(ax, labels, vals, cols, fmt)
        ax.set_title(f'{name}, {sense}'); ax.set_xlim(0, max(vals) * 1.22)
        if ax is not axs[0]:
            ax.set_yticklabels([])
    fig.suptitle('Long-axis views (2-, 3-, 4-chamber) that no method received; 100 validation subjects, every other short-axis slice given',
                 x=0.01, ha='left', fontsize=13, weight='bold', y=1.06)
    fig.tight_layout(w_pad=1.5)
    save(fig, 'lax_views')


def chart_guidance():
    """Photometric guidance during sampling: PSNR on the input (seen) and the withheld slices against the scale."""
    g = json.load(open(RES / 'ablations_validation.json'))['guidance_on_e_352k_16_val_subjects']
    lam = g['lambda']; x = np.arange(len(lam))
    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    for key, col, lab in (('at_clean_estimate', OURS, 'gradient at the clean estimate'), ('at_zt', BASE, 'gradient at the noisy sample')):
        ax.plot(x, g[key]['observed'], color=col, lw=2.2, ls='--', marker='s', ms=6, mec='white', mew=1.2)
        ax.plot(x, g[key]['held_out'], color=col, lw=2.4, marker='o', ms=7, mec='white', mew=1.5, label=lab)
    ax.text(0.08, g['at_zt']['observed'][0] + 0.45, 'input slices (seen)', fontsize=11, color=INK)
    ax.text(0.08, g['at_zt']['held_out'][0] + 0.45, 'withheld slices', fontsize=11, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(lam); ax.set_xlim(-0.3, len(lam) - 0.7)
    ax.set_xlabel('guidance scale (0 = default)'); ax.set_ylabel('PSNR (dB)')
    ax.set_title('Photometric guidance during sampling'); ax.grid(axis='y', color=LIGHT, lw=0.8); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc='lower left', fontsize=11, title='solid: withheld slices   dashed: input slices', title_fontsize=10)
    save(fig, 'guidance')


def chart_speed():
    f = RES / 'h2_test/timing.json'
    g = RES / 'h2_test/variability_steps.json'
    if not (f.exists() and g.exists()):
        return
    t = json.load(open(f)); sw = json.load(open(g))['steps_sweep']
    steps = sorted(int(s) for s in sw)
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.0))
    ax = axs[0]
    ts = [t['time_s'][str(s)] for s in steps]
    ax.plot(steps, ts, color=OURS, lw=2.2, marker='o', ms=7, mec='white', mew=1.5)
    for s_, tt in zip(steps, ts):
        ax.text(s_ * 0.93, tt + 0.05 * max(ts), f'{tt:.2f} s', ha='right', fontsize=10, color=OURS)
    ax.set_xscale('log'); ax.set_xticks(steps); ax.set_xticklabels(steps); ax.minorticks_off()
    ax.set_ylim(0, max(ts) * 1.2)
    ax.set_xlabel('sampling steps'); ax.set_ylabel('seconds per subject'); ax.set_title(f'Sampling time ({t["gpu"]})')
    ax.grid(axis='y', color=LIGHT, lw=0.8); ax.set_axisbelow(True)
    ax = axs[1]
    ph = [sw[str(s)]['psnr_held'] for s in steps]
    ax.plot(steps, ph, color=OURS, lw=2.2, marker='o', ms=7, mec='white', mew=1.5)
    for s_, p in zip(steps, ph):
        ax.text(s_, p + 0.06, f'{p:.2f}', ha='center', fontsize=10, color=OURS)
    ax.set_xscale('log'); ax.set_xticks(steps); ax.set_xticklabels(steps); ax.minorticks_off()
    ax.set_ylim(min(ph) - 0.4, max(ph) + 0.4)
    ax.set_xlabel('sampling steps'); ax.set_ylabel('PSNR on the withheld slices (dB)')
    ax.set_title(f'Quality against steps ({sw[str(steps[0])]["subjects"]} test subjects)')
    ax.grid(axis='y', color=LIGHT, lw=0.8); ax.set_axisbelow(True)
    fig.tight_layout(w_pad=3)
    save(fig, 'speed')


def chart_ladder():
    a = json.load(open(RES / 'ablations_validation.json'))['ladder']
    fig, ax = plt.subplots(figsize=(14, 4.6))
    x = np.arange(len(a)); v = [r['sax_psnr'] for r in a]; l = [r['lax_psnr'] for r in a]
    cols = [BASE] * 4 + [OURS, LIGHT]
    ax.bar(x, v, 0.62, color=cols)
    for xx, vv, r in zip(x, v, a):
        ax.text(xx, vv + 0.2, f'{vv:.2f}', ha='center', weight='bold', color=INK)
    for i in range(1, 5):
        ax.text(i - 0.5, max(v[i], v[i - 1]) + 1.25, f'+{v[i] - v[i - 1]:.2f}', ha='center', fontsize=11,
                color=OURS if i == 4 else GREY, weight='bold' if i == 4 else 'normal')
    ax.plot(x, l, color=INK, lw=1.4, marker='o', ms=5, ls=':')
    ax.text(x[-1] + 0.4, l[-1], 'unseen\nlong-axis views', fontsize=10, va='center', color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(['(a) image features\nonly (DINOv2)', '(b) + acquisition\ngeometry', '(c) learned patch\nembedding',
                        '(d) + 3D position\nencoding', '(e) + rendering\nsupervision (ours)', '(f) + semantic\nchannels (optional)'],
                       fontsize=10)
    ax.set_ylim(12, 24); ax.set_xlim(-0.6, len(a) + 0.3); ax.set_ylabel('PSNR on withheld slices (dB)'); ax.tick_params(axis='x', length=0)
    ax.set_title('What each component adds (validation set)')
    save(fig, 'ablation_ladder')


def chart_design():
    a = json.load(open(RES / 'ablations_validation.json'))
    groups = [('Patch size (pixels)', a['scaling_from_f']['patch_size'], 'sax'), ('Number of Gaussians', a['scaling_from_f']['n_gaussians'], 'sax'),
              ('Model size', a['scaling_from_f']['model_size'], 'sax'), ('Training subjects', a['scaling_from_f']['train_subjects_B'], 'sax'),
              ('Rendering-loss weight', [dict(value=r['w_max'], sax=r['sax'], default=r.get('default')) for r in a['render_weight_on_e_150k']], 'sax')]
    fig, axs = plt.subplots(1, 5, figsize=(16, 3.3), sharey=True)
    for ax, (title, rows, k) in zip(axs, groups):
        x = np.arange(len(rows)); v = [r[k] for r in rows]
        ax.bar(x, v, 0.6, color=[OURS if r.get('default') else BASE for r in rows])
        for xx, vv in zip(x, v):
            ax.text(xx, vv + 0.06, f'{vv:.2f}', ha='center', fontsize=10.5, color=INK)
        ax.set_xticks(x); ax.set_xticklabels([str(r['value']) for r in rows]); ax.tick_params(axis='x', length=0)
        ax.set_title(title, fontsize=12); ax.set_ylim(19, 21.4)
    axs[0].set_ylabel('PSNR on withheld slices (dB)')
    fig.text(0.01, -0.04, 'Red: default. One factor changed at a time (validation set; rendering-loss weight at 150k steps, the others at each '
                          "run's last evaluated step).", fontsize=10, color=GREY)
    fig.tight_layout()
    save(fig, 'design_choices')



def chart_variability():
    f = RES / 'h2_test/variability_steps.json'
    if not f.exists():
        return
    r = json.load(open(f)); s = r['summary']
    sub = pd.read_csv(RES / 'h2_test/variability_subjects.csv')
    fig, axs = plt.subplots(1, 4, figsize=(17, 3.9))
    ax = axs[0]
    vals = [s['std/input']['mean'], s['std/held']['mean'], s['std/la']['mean']]
    ax.bar(range(3), vals, 0.6, color=[BASE, OURS, OURS])
    for i, v in enumerate(vals):
        ax.text(i, v + 0.0006, f'{v:.3f}', ha='center', weight='bold', color=INK)
    ax.set_xticks(range(3)); ax.set_xticklabels(['input\nslices', 'withheld\nslices', 'long-axis\nviews']); ax.tick_params(axis='x', length=0)
    ax.set_ylabel('std between samples (intensity 0-1)'); ax.set_title(f'Samples differ {vals[1] / vals[0]:.1f}x more\nwhere nothing was measured', fontsize=12)
    ax = axs[1]
    d = r['la_distance']; e = np.array(d['bin_edges_mm']); c = (e[:-1] + e[1:]) / 2
    ax.plot(c, d['std'], color=OURS, lw=2.2, marker='o', ms=6, mec='white', mew=1.2)
    ax.set_xlabel('distance to the nearest input slice (mm)'); ax.set_ylabel('std between samples')
    ax.set_title('Variability grows away\nfrom the input slices (long-axis views)', fontsize=12)
    ax.grid(axis='y', color=LIGHT, lw=0.8); ax.set_axisbelow(True)
    ax = axs[2]
    rho = sub['spearman_std_error_held'].dropna()
    ax.hist(rho, bins=np.linspace(rho.min() - 0.01, rho.max() + 0.01, 15), color=OURS, alpha=0.85, edgecolor='white'); ax.set_xlim(0, 1)
    ax.axvline(rho.mean(), color=INK, lw=1.4)
    ax.text(rho.mean(), ax.get_ylim()[1] * 0.95, f' mean {rho.mean():.2f}', color=INK, va='top')
    ax.set_xlabel('rank correlation of variability and error,\nper subject (withheld slices)'); ax.set_ylabel('test subjects')
    ax.set_title('Variability indicates\nwhere the error is', fontsize=12)
    ax = axs[3]
    Ms = sorted(int(k.split('mean')[1]) for k in s if k.startswith('psnr/held/mean'))
    v = [s[f'psnr/held/mean{m}']['mean'] for m in Ms]
    ax.plot(range(len(Ms)), v, color=OURS, lw=2.2, marker='o', ms=7, mec='white', mew=1.5)
    for i, vv in enumerate(v):
        ax.text(i, vv + 0.07, f'{vv:.2f}', ha='center', fontsize=10, color=OURS)
    ax.set_xticks(range(len(Ms))); ax.set_xticklabels(Ms); ax.set_ylim(min(v) - 0.3, max(v) + 0.4)
    ax.set_xlabel('samples averaged'); ax.set_ylabel('PSNR on withheld slices (dB)')
    ax.set_title('Averaging samples\nimproves the estimate', fontsize=12); ax.grid(axis='y', color=LIGHT, lw=0.8); ax.set_axisbelow(True)
    fig.tight_layout(w_pad=2.5)
    save(fig, 'variability')






def chart_downstream():
    """Frozen subject features on the downstream tasks of the ViTa paper (3,182 subjects, 5-fold CV, the same linear
    probe for every model): R^2 of the regression targets and AUC of the classification targets, one row per target,
    one dot per model."""
    f = RES / 'downstream_vita_protocol/probes.json'
    if not f.exists():
        return
    d = json.load(open(f))
    models = [('h2 layer 8, t = 1', 'Ours (h2, layer 8)', OURS, 'o'), ('ViTa mean token', 'ViTa (mean token)', '#A2AD00', 'o'),
              ('DINOv2 mean', 'DINOv2 (mean)', '#E37222', 'o')]
    reg = [('LVEDV', 'LVEDV'), ('LVM', 'LV mass'), ('RVEDV', 'RVEDV'), ('LVESV', 'LVESV *'), ('LVSV', 'LVSV *'), ('LVEF', 'LVEF *'),
           ('LVCO', 'LVCO *'), ('RVESV', 'RVESV *'), ('RVSV', 'RVSV *'), ('RVEF', 'RVEF *'), ('BMI', 'BMI'), ('weight', 'weight'),
           ('height', 'height'), ('age', 'age'), ('SBP', 'systolic BP'), ('pulse', 'pulse')]
    cls = [('sex', 'sex'), ('CAD', 'coronary artery disease'), ('infarct', 'infarct'), ('hypertension', 'hypertension'), ('diabetes', 'diabetes')]
    paper = {'CAD': 0.770, 'infarct': 0.817, 'hypertension': 0.746, 'diabetes': 0.813}      # ViTa paper, fine-tuned
    fig, axs = plt.subplots(2, 1, figsize=(10.5, 10.2), gridspec_kw=dict(height_ratios=[len(reg), len(cls)], hspace=0.22))

    def rows(ax, items, get, lo, hi, xlabel, ref=None):
        for i, (k, lab) in enumerate(items):
            y = len(items) - 1 - i
            vals = [get(k, m) for m, *_ in models]
            ax.plot([min(vals), max(vals)], [y, y], color=LIGHT, lw=3, zorder=1, solid_capstyle='round')
            for (m, name, col, mk), v, dy in zip(models, vals, (0.14, 0.0, -0.14)):
                ax.scatter([v], [y + dy], s=70, color=col, edgecolor='white', linewidth=1.3, zorder=3, label=name if i == 0 else None)
            if ref and k in ref:
                ax.scatter([ref[k]], [y], s=70, facecolor='none', edgecolor=GREY, linewidth=1.6, marker='D', zorder=2,
                           label='ViTa fine-tuned (paper)' if k == 'CAD' else None)
        ax.set_yticks(range(len(items))); ax.set_yticklabels([lab for _, lab in items][::-1], fontsize=12)
        ax.set_ylim(-0.7, len(items) - 0.3); ax.set_xlim(lo, hi); ax.set_xlabel(xlabel)
        ax.grid(axis='x', color=LIGHT, lw=0.8); ax.set_axisbelow(True); ax.tick_params(axis='y', length=0)
        ax.spines['left'].set_visible(False)

    rows(axs[0], reg, lambda k, m: d['reg'][k][m]['r2'], 0.0, 1.0, 'R² (5-fold cross-validation; * needs end-systole, which our model does not see)')
    axs[0].set_title(f'Regression targets: R²  ({d["n"]} subjects, frozen features, linear probe)')
    rows(axs[1], cls, lambda k, m: d['cls'][k][m]['auc'], 0.5, 1.0, 'AUC (5-fold cross-validation)', paper)
    axs[1].set_title('Classification targets: AUC')
    h, l = axs[1].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=4, frameon=False, fontsize=12, bbox_to_anchor=(0.5, 0.015), handletextpad=0.3)
    save(fig, 'downstream_probes')


# the rendering-loss weight sweep: (run, label, x); non-integer x: not part of the sweep. Since 2026-12-08 the sweep of the
# paper is the one with Hungarian noise pairing (noise_coupling = ot_xyz in every checkpoint, runs/selene): weights 0 to 50
# are the h2ot_rs* runs stopped at 214k / 190k / 190k / 190k / 192k steps, weights 75 and 150 are h2_rs75 / h2_rs150 at 325k.
PD_RUNS = [('h2ot_rs0', '0', 0), ('h2ot_rs5', '5', 1), ('h2ot_rs12p5', '12.5', 2), ('h2ot_rs25', '25', 3), ('h2ot_rs50', '50', 4),
           ('h2_rs75', '75', 5), ('h2_rs150', '150', 6)]
# The earlier sweep with independent pairing (results kept in assets/results/render_weight/*_independent.json): weights 0, 5,
# 12.5 and 50 are the LRZ checkpoints at 478k, 310k, 308k and 352k steps, weight 25 is runs/selene/h2_rs25 at 325k. Never mix
# the two lists on one curve: they differ in the pairing.
PD_RUNS_INDEPENDENT = [('h1_latest', '0', 0), ('h2_rs5', '5', 1), ('h2_rs12p5', '12.5', 2), ('h2_rs25', '25', 3), ('h2_latest', '50', 4),
                       ('H2_lpips', '50\n+ LPIPS', 5.3), ('H2_lpips_gan', '50\n+ LPIPS\n+ GAN', 6.3)]


def collect_render_weight():
    """runs/presentation_eval/pd (heldout_world + presentation_eval per checkpoint; val split, every other slice
    withheld) -> assets/results/render_weight/render_weight.json."""
    out = {}
    for run, label, _ in PD_RUNS:
        f, g = EVAL / f'pd/val_{run}/summary.json', EVAL / f'pd/var_{run}/variability_steps.json'
        if not f.exists():
            continue
        s = json.load(open(f))
        r = {k.split('/', 1)[1]: v for k, v in s.items() if k.startswith(run + '/')}
        r['linear_fid_holdout'] = s.get('linear/fid_holdout'); r['label'] = label.replace('\n', ' ')
        if g.exists():
            v = json.load(open(g))['summary']
            r.update(std_input=v['std/input']['mean'], std_holdout=v['std/held']['mean'], std_la=v['std/la']['mean'],
                     mae_holdout=v['mae/held/sample']['mean'], psnr_holdout_mean_of_samples=v[sorted(k for k in v if k.startswith('psnr/held/mean'))[-1]]['mean'])
        out[run] = r
    if out:
        (RES / 'render_weight').mkdir(parents=True, exist_ok=True)
        json.dump(out, open(RES / 'render_weight/render_weight.json', 'w'), indent=1)
        print('wrote', RES / 'render_weight/render_weight.json', list(out))


def chart_render_weight():
    """Weight of the rendering loss (0 ... 50) and the perceptual losses added at weight 50: every metric on the
    withheld slices, the diversity of the samples, the input slices and the long-axis views; and the
    perception-distortion plane (FID against PSNR)."""
    f = RES / 'render_weight/render_weight.json'
    if not f.exists():
        return
    d = json.load(open(f))
    runs = [(r, lab, x) for r, lab, x in PD_RUNS if r in d]
    sweep = [(r, lab, x) for r, lab, x in runs if x == int(x)]
    extra = [(r, lab, x) for r, lab, x in runs if x != int(x)]
    ecol = {'H2_lpips': '#A2AD00', 'H2_lpips_gan': '#E37222'}
    panels = [('psnr_holdout', 'Withheld slices: PSNR (dB)\n(higher is better)'), ('ssim_holdout', 'Withheld slices: SSIM\n(higher is better)'),
              ('lpips_holdout', 'Withheld slices: LPIPS\n(lower is better)'), ('fid_holdout', 'Withheld slices: FID\n(lower is better)'),
              ('std_holdout', 'Withheld slices: spread between samples\n(diversity)'), ('psnr', 'Input slices: PSNR (dB)\n(higher is better)'),
              ('psnr_la', 'Long-axis views: PSNR (dB)\n(higher is better)'), ('fid_la', 'Long-axis views: FID\n(lower is better)')]
    fig, axs = plt.subplots(2, 4, figsize=(19, 8.4))
    for ax, (k, title) in zip(axs.ravel(), panels):
        pts = [(x, d[r][k]) for r, _, x in sweep if d[r].get(k) is not None]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=OURS, lw=2.6, marker='o', ms=8, mec='white', mew=1.4)
        for r, _, x in extra:
            if d[r].get(k) is not None:
                ax.plot([x], [d[r][k]], ls='', marker='D', ms=9, color=ecol[r], mec='white', mew=1.2)
        vals = [d[r][k] for r, _, _ in runs if d[r].get(k) is not None]
        fmt = '{:.1f}' if max(vals) > 10 else '{:.3f}'
        for r, _, x in runs:
            if d[r].get(k) is not None:
                ax.annotate(fmt.format(d[r][k]), (x, d[r][k]), textcoords='offset points', xytext=(0, 9), ha='center', fontsize=10, color=INK)
        ax.set_xticks([x for _, _, x in runs]); ax.set_xticklabels([lab for _, lab, _ in runs], fontsize=10)
        ax.set_xlim(-0.5, max(x for _, _, x in runs) + 0.6)
        lo, hi = min(vals), max(vals); ax.set_ylim(lo - 0.12 * (hi - lo + 1e-9), hi + 0.2 * (hi - lo + 1e-9))
        ax.set_title(title, fontsize=12); ax.grid(axis='y', color=LIGHT, lw=0.8); ax.set_axisbelow(True)
    for ax in axs[1]:
        ax.set_xlabel('weight of the rendering loss')
    fig.suptitle('Weight of the rendering loss, and perceptual losses added to it (100 validation subjects, every other slice withheld)',
                 x=0.01, ha='left', fontsize=13, weight='bold', y=1.0)
    fig.tight_layout(w_pad=2, h_pad=1.6, rect=(0, 0, 1, 0.975))
    save(fig, 'render_weight')
    # the perception-distortion plane
    fig, ax = plt.subplots(figsize=(7.4, 5.4))
    xs = [d[r]['psnr_holdout'] for r, _, _ in sweep]; ys = [d[r]['fid_holdout'] for r, _, _ in sweep]
    ax.plot(xs, ys, color=OURS, lw=2.2, marker='o', ms=9, mec='white', mew=1.4)
    for (r, lab, _), x, y in zip(sweep, xs, ys):
        ax.annotate(f'weight {lab}', (x, y), textcoords='offset points', xytext=(8, 6), fontsize=11, color=OURS)
    for r, lab, _ in extra:
        ax.plot([d[r]['psnr_holdout']], [d[r]['fid_holdout']], ls='', marker='D', ms=10, color=ecol[r], mec='white', mew=1.2)
        ax.annotate(lab.replace('\n', ' ').replace('50 ', ''), (d[r]['psnr_holdout'], d[r]['fid_holdout']), textcoords='offset points',
                    xytext=(8, -14), fontsize=11, color=ecol[r])
    ax.set_xlabel('PSNR on the withheld slices (dB): less distortion to the right'); ax.set_ylabel('FID on the withheld slices: more realistic downwards')
    ax.set_title('Perception against distortion'); ax.grid(color=LIGHT, lw=0.8); ax.set_axisbelow(True)
    save(fig, 'render_weight_tradeoff')


def chart_render_weight_planes():
    """Two views of the rendering-loss weight, each for LPIPS and for FID as the second quantity: the plane (PSNR
    against the second quantity, one point per model) and the weight on the x axis with PSNR on the left and the second
    quantity on the right axis."""
    f = RES / 'render_weight/render_weight.json'
    if not f.exists():
        return
    d = json.load(open(f))
    runs = [(r, lab, x) for r, lab, x in PD_RUNS if r in d]
    sweep = [(r, lab, x) for r, lab, x in runs if x == int(x)]
    extra = [(r, lab, x) for r, lab, x in runs if x != int(x)]
    ecol = {'H2_lpips': '#A2AD00', 'H2_lpips_gan': '#E37222'}
    for key, name, fmt in (('lpips_holdout', 'LPIPS', '{:.3f}'), ('fid_holdout', 'FID', '{:.0f}')):
        if any(d[r].get(key) is None for r, _, _ in runs):
            continue
        tag = key.split('_')[0]
        # 1. the plane
        fig, ax = plt.subplots(figsize=(7.8, 5.6))
        xs = [d[r]['psnr_holdout'] for r, _, _ in sweep]; ys = [d[r][key] for r, _, _ in sweep]
        ax.plot(xs, ys, color=OURS, lw=2.2, marker='o', ms=10, mec='white', mew=1.5, zorder=3)
        for (r, lab, _), x, y in zip(sweep, xs, ys):
            ax.annotate(f'weight {lab}', (x, y), textcoords='offset points', xytext=(9, 7), fontsize=11, color=OURS)
        for r, lab, _ in extra:
            ax.plot([d[r]['psnr_holdout']], [d[r][key]], ls='', marker='D', ms=10, color=ecol[r], mec='white', mew=1.3, zorder=3)
            ax.annotate(lab.replace('\n', ' ').replace('50 + ', '+ '), (d[r]['psnr_holdout'], d[r][key]), textcoords='offset points',
                        xytext=(9, -15), fontsize=11, color=ecol[r])
        ax.set_xlabel('PSNR on the withheld slices (dB), higher is better'); ax.set_ylabel(f'{name} on the withheld slices, lower is better')
        ax.invert_yaxis()                                                    # better is up and to the right
        ax.set_title(f'PSNR against {name} for each weight of the rendering loss'); ax.grid(color=LIGHT, lw=0.8); ax.set_axisbelow(True)
        ax.annotate('better', xy=(0.93, 0.30), xytext=(0.74, 0.10), xycoords='axes fraction', fontsize=11, color=GREY,
                    arrowprops=dict(arrowstyle='->', color=GREY))
        save(fig, f'render_weight_plane_{tag}')
        # 2. the weight on the x axis, PSNR left, the second quantity right
        fig, ax = plt.subplots(figsize=(8.6, 5.2))
        xw = [x for _, _, x in sweep]
        ax.plot(xw, xs, color=OURS, lw=2.6, marker='o', ms=9, mec='white', mew=1.4)
        ax.set_ylabel('PSNR on the withheld slices (dB)', color=OURS); ax.tick_params(axis='y', colors=OURS)
        ax2 = ax.twinx(); ax2.spines['top'].set_visible(False); ax2.spines['right'].set_visible(True)
        ax2.plot(xw, ys, color='#E37222', lw=2.6, marker='s', ms=8, mec='white', mew=1.4)
        ax2.set_ylabel(f'{name} on the withheld slices (lower is better)', color='#E37222'); ax2.tick_params(axis='y', colors='#E37222')
        for x, v in zip(xw, xs):
            ax.annotate(f'{v:.1f}', (x, v), textcoords='offset points', xytext=(0, 9), ha='center', fontsize=10, color=OURS)
        for x, v in zip(xw, ys):
            ax2.annotate(fmt.format(v), (x, v), textcoords='offset points', xytext=(0, -16), ha='center', fontsize=10, color='#E37222')
        ax.set_xticks(xw); ax.set_xticklabels([lab for _, lab, _ in sweep]); ax.set_xlabel('weight of the rendering loss')
        ax.margins(y=0.14); ax2.margins(y=0.18)
        ax.set_title(f'PSNR and {name} against the weight of the rendering loss'); ax.grid(axis='y', color=LIGHT, lw=0.8); ax.set_axisbelow(True)
        save(fig, f'render_weight_dual_{tag}')


def collect_sampling_steps():
    """runs/presentation_eval/sampling_steps/knobs.json
    -> assets/results/sampling_steps/sampling_steps.json, keyed by the number of Euler steps."""
    f = EVAL / 'sampling_steps/knobs.json'
    if not f.exists():
        return
    k = json.load(open(f))
    out = {n[6:]: v for n, v in k.items() if n.startswith('steps_')}
    (RES / 'sampling_steps').mkdir(parents=True, exist_ok=True)
    json.dump(out, open(RES / 'sampling_steps/sampling_steps.json', 'w'), indent=1)
    print('wrote', RES / 'sampling_steps/sampling_steps.json', sorted(out, key=int))


def chart_sampling_steps():
    """The number of sampling steps (the main model): every metric against the steps, the PSNR-LPIPS and PSNR-FID
    planes, and the steps on the x axis with PSNR on the left and LPIPS / FID on the right axis."""
    f = RES / 'sampling_steps/sampling_steps.json'
    if not f.exists():
        return
    d = json.load(open(f))
    steps = sorted(int(s) for s in d)
    xs = np.arange(len(steps))
    g = lambda k: [d[str(s)].get(k) for s in steps]
    panels = [('psnr_holdout', 'Withheld slices: PSNR (dB)\n(higher is better)'), ('ssim_holdout', 'Withheld slices: SSIM\n(higher is better)'),
              ('lpips_holdout', 'Withheld slices: LPIPS\n(lower is better)'), ('fid_holdout', 'Withheld slices: FID\n(lower is better)'),
              ('std_holdout', 'Withheld slices: spread between samples\n(diversity)'), ('psnr', 'Input slices: PSNR (dB)\n(higher is better)'),
              ('psnr_la', 'Long-axis views: PSNR (dB)\n(higher is better)'), ('fid_la', 'Long-axis views: FID\n(lower is better)')]
    fig, axs = plt.subplots(2, 4, figsize=(19, 8.2))
    for ax, (k, title) in zip(axs.ravel(), panels):
        v = g(k)
        if any(x is None for x in v):
            ax.axis('off'); continue
        ax.plot(xs, v, color=OURS, lw=2.6, marker='o', ms=8, mec='white', mew=1.4)
        fmt = '{:.1f}' if max(v) > 10 else '{:.3f}'
        for x, y in zip(xs, v):
            ax.annotate(fmt.format(y), (x, y), textcoords='offset points', xytext=(0, 9), ha='center', fontsize=10, color=INK)
        ax.set_xticks(xs); ax.set_xticklabels(steps); ax.margins(y=0.18)
        ax.set_title(title, fontsize=12); ax.grid(axis='y', color=LIGHT, lw=0.8); ax.set_axisbelow(True)
    for ax in axs[1]:
        ax.set_xlabel('sampling steps')
    fig.suptitle('Number of sampling steps (100 validation subjects, every other slice withheld; 50 steps is the default)', x=0.01, ha='left',
                 fontsize=13, weight='bold', y=1.0)
    fig.tight_layout(w_pad=2, h_pad=1.6, rect=(0, 0, 1, 0.975))
    save(fig, 'sampling_steps')
    ps = g('psnr_holdout')
    for key, name, fmt in (('lpips_holdout', 'LPIPS', '{:.3f}'), ('fid_holdout', 'FID', '{:.0f}')):
        ys = g(key)
        if any(y is None for y in ys):
            continue
        tag = key.split('_')[0]
        fig, ax = plt.subplots(figsize=(7.8, 5.6))
        ax.plot(ps, ys, color=OURS, lw=2.2, marker='o', ms=10, mec='white', mew=1.5, zorder=3)
        off = {25: (4, 10), 50: (-4, 22), 100: (-62, -4)}                  # the last points lie close together
        for s_, x, y in zip(steps, ps, ys):
            ax.annotate(f'{s_} steps', (x, y), textcoords='offset points', xytext=off.get(s_, (9, 7)), fontsize=11, color=OURS)
        ax.set_xlabel('PSNR on the withheld slices (dB), higher is better'); ax.set_ylabel(f'{name} on the withheld slices, lower is better')
        ax.invert_yaxis(); ax.margins(0.12)
        ax.set_title(f'PSNR against {name} for each number of sampling steps'); ax.grid(color=LIGHT, lw=0.8); ax.set_axisbelow(True)
        ax.annotate('better', xy=(0.42, 0.60), xytext=(0.26, 0.42), xycoords='axes fraction', fontsize=11, color=GREY,
                    arrowprops=dict(arrowstyle='->', color=GREY))
        save(fig, f'sampling_steps_plane_{tag}')
        fig, ax = plt.subplots(figsize=(8.6, 5.2))
        ax.plot(xs, ps, color=OURS, lw=2.6, marker='o', ms=9, mec='white', mew=1.4)
        ax.set_ylabel('PSNR on the withheld slices (dB)', color=OURS); ax.tick_params(axis='y', colors=OURS)
        ax2 = ax.twinx(); ax2.spines['top'].set_visible(False); ax2.spines['right'].set_visible(True)
        ax2.plot(xs, ys, color='#E37222', lw=2.6, marker='s', ms=8, mec='white', mew=1.4)
        ax2.set_ylabel(f'{name} on the withheld slices (lower is better)', color='#E37222'); ax2.tick_params(axis='y', colors='#E37222')
        for x, v in zip(xs, ps):
            ax.annotate(f'{v:.1f}', (x, v), textcoords='offset points', xytext=(0, 9), ha='center', fontsize=10, color=OURS)
        for x, v in zip(xs, ys):
            ax2.annotate(fmt.format(v), (x, v), textcoords='offset points', xytext=(0, -16), ha='center', fontsize=10, color='#E37222')
        ax.set_xticks(xs); ax.set_xticklabels(steps); ax.set_xlabel('sampling steps')
        ax.margins(y=0.14); ax2.margins(y=0.18)
        ax.set_title(f'PSNR and {name} against the number of sampling steps'); ax.grid(axis='y', color=LIGHT, lw=0.8); ax.set_axisbelow(True)
        save(fig, f'sampling_steps_dual_{tag}')


def chart_guidance_sweep():
    """Guidance at the clean estimate, 100 steps: PSNR on the seen and the withheld slices against the scale for every
    schedule (left, middle), and the best setting of every update variant as the change against no guidance (right)."""
    f, g = RES / 'guidance_sweep/schedules.json', RES / 'guidance_sweep/variants.json'
    if not (f.exists() and g.exists()):
        return
    s = json.load(open(f)); v = json.load(open(g))
    names = {'const': 'constant', 'ramp1': 'linear ramp', 'ramp2': 'quadratic ramp', 'ramp5': 'ramp as in training', 'late50': 'on from t = 0.5',
             'late80': 'on from t = 0.8'}
    cols = [OURS, '#64A0C8', '#003359', '#E37222', '#A2AD00', GREY]
    fig, axs = plt.subplots(1, 3, figsize=(19, 4.9), gridspec_kw=dict(width_ratios=[1, 1, 1.25]))
    for ax, key, title in ((axs[0], 'psnr', 'Seen (input) slices'), (axs[1], 'psnr_holdout', 'Withheld slices')):
        for (n, lab), c in zip(names.items(), cols):
            d = s['schedules'][n]; xs = sorted(int(k) for k in d)
            ax.plot([0] + xs, [s['baseline'][key]] + [d[str(x)][key] for x in xs], color=c, lw=2.0, marker='o', ms=4, label=lab)
        ax.axhline(s['baseline'][key], color=LIGHT, lw=1, zorder=0)
        ax.set_xlabel('guidance scale'); ax.set_ylabel('PSNR (dB)'); ax.set_title(f'{title}: every schedule of the scale', fontsize=12)
        ax.grid(axis='y', color=LIGHT, lw=0.8); ax.set_axisbelow(True)
    axs[0].legend(frameon=False, fontsize=10, loc='lower left')
    ax = axs[2]
    vn = {'inner3': '3 gradient steps per sampling step', 'inner5': '5 gradient steps per sampling step', 'adam': 'Adam-style scaling',
          'adam_late': 'Adam-style scaling, from t = 0.5', 'eclip02': 'element-wise clipping (0.02)', 'eclip05': 'element-wise clipping (0.05)'}
    rows = []
    d = s['schedules']['const']; k = max(d, key=lambda q: d[q]['psnr'])
    rows.append(('plain guidance (best scale)', d[k]['psnr'] - s['baseline']['psnr'], d[k]['psnr_holdout'] - s['baseline']['psnr_holdout']))
    for n, lab in vn.items():
        d = v['schedules'][n]; k = max(d, key=lambda q: d[q]['psnr'])
        rows.append((lab, d[k]['psnr'] - v['baseline']['psnr'], d[k]['psnr_holdout'] - v['baseline']['psnr_holdout']))
    rows.sort(key=lambda r: r[1])
    y = np.arange(len(rows))
    ax.barh(y + 0.19, [r[1] for r in rows], 0.36, color=OURS, label='seen slices')
    ax.barh(y - 0.19, [r[2] for r in rows], 0.36, color=BASE, label='withheld slices')
    for yy, r in zip(y, rows):
        ax.text(r[1] + 0.02, yy + 0.19, f'{r[1]:+.2f}', va='center', fontsize=10, color=INK)
        ax.text(min(r[2], 0) - 0.02, yy - 0.19, f'{r[2]:+.2f}', va='center', ha='right', fontsize=10, color=INK)
    ax.axvline(0, color=INK, lw=0.8); ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=10.5); ax.tick_params(axis='y', length=0)
    ax.set_xlim(-0.6, 1.6); ax.set_xlabel('change of the PSNR against no guidance (dB)'); ax.spines['left'].set_visible(False)
    ax.set_title('Best setting of every update variant', fontsize=12); ax.legend(frameon=False, fontsize=10, loc='lower right')
    fig.suptitle(f'Photometric guidance at the clean estimate, 100 sampling steps ({s["subjects"]} validation subjects; variants: {v["subjects"]})',
                 x=0.01, ha='left', fontsize=13, weight='bold', y=1.02)
    fig.tight_layout(w_pad=2)
    save(fig, 'guidance_sweep')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('what', nargs='?', default='all', choices=('all', 'collect', 'baselines', 'charts'))
    a = ap.parse_args()
    if a.what in ('all', 'collect'):
        collect()
        collect_sweep_baselines()
        collect_render_weight()
        collect_sampling_steps()
    if a.what == 'baselines':                      # reads the compression study's folders (NFS, read-only)
        collect_baselines()
    if a.what in ('all', 'charts'):
        for f in (chart_main, chart_sweep, chart_lax, chart_speed, chart_ladder, chart_design, chart_guidance, chart_variability,
                  chart_baselines, chart_baselines_sparsity, chart_posthoc, chart_time_quality, chart_downstream, chart_render_weight, chart_render_weight_planes, chart_sampling_steps, chart_guidance_sweep):
            f()


if __name__ == '__main__':
    main()
