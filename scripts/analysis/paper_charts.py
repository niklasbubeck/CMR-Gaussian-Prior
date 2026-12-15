"""Charts of the paper (main text and appendix) in the style of assets/VISUALIZATION.md: drawn at the final width
(6 in), no titles inside the figure, panel labels (a), (b), ..., one blue for our method, the project's fixed colours
for the baselines, thin axes, a shared legend. Reads assets/results only; writes assets/visuals/paper/<name>.{pdf,png}.

    python scripts/analysis/paper_charts.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import presentation_charts as P  # noqa: E402  (data helpers and the method colours)

RES, OUT = Path('assets/results'), Path('assets/visuals/paper')
# Which evaluation the charts read (scripts/analysis/final_results.py sets these to the test split and the final model):
MAINSET, BASESET, SPLIT = 'h2_val', 'baselines_val', 'val'      # folders in RES of our model / the baselines' curves; the split in run folders
POSTHOC_ROOT = Path('runs/presentation_eval')                   # the post-hoc fits started from the prior's sample
OURS_WEIGHT = '50'                                              # the rendering-loss weight highlighted as ours in the weight sweep
BLUE, DARK, LIGHTBLUE, GREY, LIGHT, INK = '#0065BD', '#003359', '#98C6EA', '#808080', '#D9D9D9', '#222222'
W = 6.0
MLAB = {'gauss_pou': 'Gaussian fitting', 'siren': 'SIREN', 'feat_grid_cohort': 'Cohort feature grid', 'metalearn': 'Meta-learned init.'}
MORDER = ['gauss_pou', 'siren', 'metalearn', 'feat_grid_cohort']


def style():
    plt.rcdefaults()
    plt.rcParams.update({'font.family': ['Liberation Sans', 'DejaVu Sans'], 'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6.5,
                         'ytick.labelsize': 6.5, 'legend.fontsize': 6.5, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2.5,
                         'ytick.major.size': 2.5, 'lines.linewidth': 1.1, 'lines.markersize': 3, 'axes.labelpad': 2, 'xtick.major.pad': 2,
                         'ytick.major.pad': 2, 'figure.facecolor': 'white', 'pdf.fonttype': 42, 'mathtext.fontset': 'dejavusans',
                         'axes.edgecolor': INK, 'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK})


# group headers of the two-group figures (time, post-hoc fit, sampling steps): not bold, with the symbol of the slice set
# (H for the withheld, A for the observed slices)
SET_SYMBOL = {'withheld slices': r'$\mathcal{H}$', 'observed slices': r'$\mathcal{A}$', 'all slices': r'$\mathcal{S}$'}


def group_header(rows):
    return f"{rows.capitalize()} ({SET_SYMBOL[rows]})" if rows in SET_SYMBOL else rows.capitalize()


def panel(ax, i, grid='y'):
    ax.text(-0.02, 1.04, f'({"abcdefgh"[i]})', transform=ax.transAxes, fontsize=7.5, weight='bold', ha='right', va='bottom')
    if grid:
        ax.grid(axis=grid, color=LIGHT, lw=0.4); ax.set_axisbelow(True)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f'{name}.pdf', bbox_inches='tight', pad_inches=0.02)
    fig.savefig(OUT / f'{name}.png', dpi=400, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    print('wrote', OUT / f'{name}.pdf')


TIMING = Path('runs/presentation_eval/timing_a6000')
TQ_FIRST_STEP = 0                # time_quality with the baselines' step sweeps: the first number of steps drawn (0: also the starting noise, at "0" left of an axis break)
TQ_REFINE = 'fit'                # time_quality: the dashed line of ours -- 'fit' (5-step sample + Gaussian fitting) or 'guidance' (100 steps + guidance)
TQ_GUIDE_TIMING = None           # ... with 'guidance': timing_guidance.json (seconds per subject per guidance budget, protocols stride2 / none)
TQ_POINTS = []                   # time_quality: further methods drawn as one point each, dicts(label, color, marker, every2=dict(t, metrics...), none=dict(...))
TQ_MARKERS = False               # ... a marker per number of steps and the step counts written at ours (False since 2026-12-10: plain lines)
# solid lines: dashes are reserved for our semi-amortised fitting (Ours + Gaussian fitting), so that no baseline reads as one of ours
GEN = {'dmcvr': dict(label='DMCVR', color='#8C8C8C', marker='^', lw=1.1), 'calid': dict(label='CaLID', color='#000000', marker='s', lw=1.2)}


def collect_timing():
    """Times per subject of every method on one RTX A6000 (runs/presentation_eval/timing_a6000: 5 validation subjects,
    every other slice given, nothing else on the GPU): the median fit time at every evaluated step of the
    optimisation-based methods, and the seconds for the withheld slices of DMCVR and CaLID."""
    if not TIMING.exists():
        return
    out = dict(gpu='NVIDIA RTX A6000', subjects=5, protocol='stride2', curves={}, seconds={})
    for m in ('siren', 'metalearn', 'gauss_pou', 'feat_grid_cohort', 'h2_posthoc5'):
        f = sorted((TIMING / m).glob('**/metrics.csv'))
        if f:
            t = pd.read_csv(f[-1])
            out['curves'][m] = dict(step=[int(v) for v in t.step], seconds=[round(float(v), 5) for v in t.train_seconds_median])
    f = sorted((TIMING / 'dmcvr').glob('*/log_eval.csv'))
    if f:
        out['seconds']['dmcvr'] = float(np.median([pd.read_csv(q).train_seconds.iloc[-1] for q in f]))
    f = sorted((TIMING / 'calid/dense').glob('*.npz'))
    if f:
        out['seconds']['calid'] = float(np.median([np.load(q)['seconds'][0] for q in f]))
    (RES / 'timing_a6000').mkdir(parents=True, exist_ok=True)
    g = TIMING / 'generative_summary.json'                                  # DMCVR and CaLID timed alone, 10 subjects per protocol
    if g.exists():
        out['generative'] = json.load(open(g)); out['seconds'] = dict(dmcvr=out['generative']['stride2']['dmcvr_s'], calid=out['generative']['stride2'].get('calid_batched_s', out['generative']['stride2']['calid_s']))   # batched sampling
    g = TIMING / 'steps10_summary.json'                                     # ours, DMCVR, CaLID (batched) with 10 steps; linear interpolation
    if g.exists():
        q = json.load(open(g))
        out['steps10'] = dict(q['stride2'], per_protocol=q)
        out['seconds'] = dict(dmcvr=q['stride2']['dmcvr'], calid=q['stride2']['calid'])
    json.dump(out, open(RES / 'timing_a6000/timing.json', 'w'), indent=1)
    print('timing', {m: v['seconds'][-1] for m, v in out['curves'].items()}, out['seconds'])


def a6000(c):
    """The curves with train_seconds replaced by the times measured on the RTX A6000 (where a method was timed)."""
    f = RES / 'timing_a6000/timing.json'
    if not f.exists():
        return c, {}
    tm = json.load(open(f))
    c = c.copy()
    for m, v in tm['curves'].items():
        sel = c.method == m
        c.loc[sel, 'train_seconds'] = np.interp(c.loc[sel, 'step'], v['step'], v['seconds'])
    return c, tm['seconds']


OBS_ALL = None   # the observed panels with ALL short-axis slices given: dict(curves=csv as baselines_curves.csv,
                 # steps=our step sweep json, timing=our sampler timing json, guided=json, prior_only=json); None: the observed slices of
                 # the every-other-slice protocol


def obs_all_data():
    """The data of the all-slices observed panels (OBS_ALL), or None while the curves are missing."""
    if not OBS_ALL or not Path(OBS_ALL['curves']).exists():
        return None
    load = lambda k: json.load(open(OBS_ALL[k])) if OBS_ALL.get(k) and Path(OBS_ALL[k]).exists() else None
    c, _ = a6000(pd.read_csv(OBS_ALL['curves']))                           # fitting: the same seconds per step as with half the slices
    tm, sw = load('timing'), load('steps')
    return dict(c=c, tm=tm['time_s'] if tm else None, sw=sw['steps'] if sw else None, gd=load('guided'), po=load('prior_only'))


def generative():
    """DMCVR, CaLID and ours per protocol: with 10 sampling steps each where that evaluation exists."""
    f10, f = RES / 'generative_baselines/metrics_10steps.csv', RES / 'generative_baselines/metrics.csv'
    return pd.read_csv(f10) if f10.exists() else (pd.read_csv(f) if f.exists() else None)


def curves():
    c = pd.read_csv(RES / BASESET / 'baselines_curves.csv')
    return c[(c.C == 12) & (c.holdout == 'stride2')]


def posthoc_of(c):
    """(method, sampling steps of the start) of the post-hoc fit: from the 5-step sample once all subjects are done."""
    t = c[c.method == 'h2_posthoc5']
    return ('h2_posthoc5', 5) if len(t) and t.n_subjects.max() >= 100 else ('h2_posthoc', 50)


def posthoc_time(c, method, steps, tm):
    ph = c[c.method == method].sort_values('step')
    st, sec = ph.step.to_numpy(float), ph.train_seconds.to_numpy(float)
    rate = (sec[-1] - sec[st == 8][0]) / (st[-1] - 8)                       # fit time without sampling and warm-up
    return ph, tm[str(steps)] + rate * st


def time_quality(name='time_quality', refine=None):
    """Quality against the time per subject. With the steps sweep of the generative baselines
    (generative_baselines/steps_sweep.json): DMCVR, CaLID and ours as curves over their number of sampling steps, from
    the first step on (TQ_FIRST_STEP = 1; 0 would add the state before any network evaluation at the position X0 left of
    a break in the time axis, hollow marker -- measured and kept in the result files, not drawn since 2026-12-10)."""
    c, tgen = a6000(curves())
    gen = generative()
    sw = json.load(open(RES / MAINSET / 'steps_sweep.json'))['steps']; tm = json.load(open(RES / 'h2_test/timing.json'))['time_s']
    gf = RES / 'generative_baselines/steps_sweep.json'
    gs = json.load(open(gf)) if gf.exists() else {}
    full = any(len(gs.get(m, {})) > 1 for m in GEN)                         # the baselines against their number of steps
    X0, XLIN = 0.0, 0.02                # zero mode: time 0 on a symmetric-log axis that is linear up to XLIN (no axis break), logarithmic beyond
    first = TQ_FIRST_STEP if full else 2
    zero = full and first == 0                                              # the 0-step points and the axis break
    steps = [s for s in sorted(int(s) for s in sw) if s >= first]
    ts = sorted(int(q) for q in tm); b_, a_ = np.polyfit(ts, [tm[str(q)] for q in ts], 1)
    t_ours = [X0 if s == 0 else tm.get(str(s), a_ + b_ * s) for s in steps]
    pm, ps = posthoc_of(c)
    ph, tph = posthoc_time(c, pm, ps, tm)
    refine = refine or TQ_REFINE
    guide = None                                                            # 'guidance': (timing per protocol, guided results withheld / all slices)
    if refine == 'guidance' and TQ_GUIDE_TIMING and Path(TQ_GUIDE_TIMING).exists():
        gf = RES / 'guidance_sweep/fitter_eval_splat.json'
        guide = dict(tm=json.load(open(TQ_GUIDE_TIMING))['time_s'], gd=json.load(open(gf)) if gf.exists() else None)
    XMAX = 400 if guide else 130                                            # the largest guidance budget takes minutes
    metrics = [('psnr', 'PSNR (dB)', ((4.5 if zero else 5.5) if full else 8, None)), ('lpips', 'LPIPS', (0.0, (1.05 if zero else 0.9) if full else 0.72))]
    fig = plt.figure(figsize=(W, 1.75))                                     # (a) withheld: PSNR, LPIPS | gap | (b) observed: PSNR, LPIPS
    outer = fig.add_gridspec(1, 2, wspace=0.2, left=0.07, right=0.995, top=0.9, bottom=0.36)      # the gap between the two groups
    axs = np.array([[fig.add_subplot(g) for g in outer[0, q].subgridspec(1, 2, wspace=0.5)] for q in range(2)])
    obs, obs_group = obs_all_data(), None
    if obs is not None and obs['tm'] and obs['sw']:                         # all slices given: ours, the post-hoc fit and the fits
        st2 = [s_ for s_ in sorted(int(q) for q in obs['sw']) if s_ >= first]
        t2 = [X0 if s_ == 0 else obs['tm'].get(str(s_), np.nan) for s_ in st2]
        ph2, tph2 = posthoc_time(obs['c'], 'h2_posthoc5', 5, obs['tm']) if (obs['c'].method == 'h2_posthoc5').any() else (ph.iloc[:0], [])
        obs_group = (obs['c'], ph2, tph2, obs['sw'], st2, t2)
    for r, (suffix, rows) in enumerate((('_holdout', 'withheld slices'), ('', 'all slices' if obs_group else 'observed slices'))):
        cc, ph_, tph_, sw_, steps_, t_ours_ = obs_group if (r == 1 and obs_group) else (c, ph, tph, sw, steps, t_ours)
        for j, (mk, mname, ylim) in enumerate(metrics):
            ax, k = axs[r, j], mk + suffix
            for m in MORDER:
                # zero mode: from the state before the first step (time 0; Gaussian fitting: after its initialisation from the images)
                t = cc[(cc.method == m) & (cc.step >= (0 if zero else 1))].sort_values('step')
                ax.plot(t.train_seconds.to_numpy(float), t[k].to_numpy(float), color=P.MCOL[m], lw=0.9, label=MLAB[m])
            if guide:                                                       # ours, 100 steps + guidance: one point per budget
                gdr = obs['gd'] if (r == 1 and obs_group) else guide['gd']
                tg = guide['tm']['none' if (r == 1 and obs_group) else 'stride2']
                if gdr:
                    ks = sorted((int(q) for q in gdr['settings'] if q in tg), key=int)
                    ax.plot([tg[str(q)] for q in ks], [gdr['settings'][str(q)][k] for q in ks], color=BLUE, lw=1.0, ls=(0, (3, 1.5)),
                            marker='D', ms=2.4, mec='white', mew=0.4, label=f"Ours ({gdr.get('sampling_steps', 100)} steps) + guidance", zorder=4.5)
            elif len(ph_):
                ax.plot(tph_, ph_[k].to_numpy(), color=BLUE, lw=1.0, ls=(0, (3, 1.5)), label=f'Ours ({ps} steps) + Gaussian fitting')
            for m, st in GEN.items():
                if r != 0:                                                  # they return the observed slices unchanged
                    continue
                if full and len(gs.get(m, {})) > 1:                         # one point per number of steps
                    ns = sorted(int(n) for n in gs[m] if int(n) >= first)
                    gx = [X0 if n == 0 else gs[m][str(n)]['seconds'] for n in ns]; gy = [gs[m][str(n)][k] for n in ns]
                    ax.plot(gx, gy, color=st['color'], lw=st.get('lw', 1.0), label=st['label'], zorder=4,
                            **(dict(marker=st['marker'], ms=3.0, mec='white', mew=0.5) if TQ_MARKERS else {}))
                    if ns[0] == 0 and TQ_MARKERS:
                        ax.plot(gx[:1], gy[:1], ls='', marker=st['marker'], ms=3.2, mfc='white', mec=st['color'], mew=0.8, zorder=4.2)
                elif gen is not None and m in tgen:                         # one point each: no optimisation curve
                    v = gen[(gen.method == m) & (gen.holdout == 'stride2')][k]
                    ax.plot([tgen[m]], [float(v.iloc[0])], ls='', marker=st['marker'], ms=3.6, color=st['color'], mec='white', mew=0.5,
                            label=st['label'], zorder=4)
            for q in TQ_POINTS:                                             # a curve over the number of sampling steps, or one point
                d = q['none'] if (r == 1 and obs_group) else q['every2']
                if 'steps' in d:                                            # {n: dict(t, metrics)}, n >= 1
                    ns = sorted(d['steps'], key=int)
                    ax.plot([d['steps'][n]['t'] for n in ns], [d['steps'][n][k] for n in ns], color=q['color'], lw=1.0,
                            label=q['label'] if r == 0 else None, zorder=4.6)
                elif k in d:
                    ax.plot([d['t']], [d[k]], ls='', marker=q['marker'], ms=3.6, color=q['color'], mec='white', mew=0.5,
                            label=q['label'] if r == 0 else None, zorder=4.6)
            yo = [sw_[str(s)][k] for s in steps_]
            dots = TQ_MARKERS or not full                                   # the step sweep of all three methods: plain lines
            ax.plot(t_ours_, yo, color=BLUE, lw=1.6, label='Ours (sampling)', zorder=5, **(dict(marker='o', ms=3.4, mec='white', mew=0.6) if dots else {}))
            if steps_[0] == 0 and TQ_MARKERS:
                ax.plot(t_ours_[:1], yo[:1], ls='', marker='o', ms=3.4, mfc='white', mec=BLUE, mew=0.9, zorder=5.2)
            for s, x in zip(steps_, t_ours_):
                # the step counts once: in (a) -- in (b) the labels fall on the fitting curves --, and with the baselines' step
                # sweeps only in the PSNR panel (in the LPIPS panel they would sit on CaLID's markers)
                if dots and r == 0 and (j == 0 or not full) and s in ((0, 1, 2, 10, 100) if full else (2, 10, 50)):
                    side = full and s in (0, 1)                                 # the steep start: beside the point
                    ax.annotate(str(s), (x, sw_[str(s)][k]), textcoords='offset points',
                                xytext=((5, -1) if zero else (5.5, -5.5)) if side else (0, 4 if mk != 'lpips' else -8),
                                ha='left' if side else 'center', va='center' if side else 'baseline', fontsize=6, color=BLUE)
            if zero:
                ax.set_xscale('symlog', linthresh=XLIN, linscale=0.35); ax.set_xlim(-0.0012, XMAX)
                ax.set_xticks([0, 0.1, 1, 10, 100]); ax.set_xticklabels(['0', '0.1', '1', '10', '100'])
            else:
                ax.set_xscale('log'); ax.set_xlim(0.02, XMAX if full else 70)
            if zero:
                pass
            elif full:
                ax.set_xticks([0.1, 1, 10, 100]); ax.set_xticklabels(['0.1', '1', '10', '100'])
            else:
                ax.set_xticks([0.1, 1, 10]); ax.set_xticklabels(['0.1', '1', '10'])
            ax.minorticks_off()
            if full:                                                        # the small marks of a log axis, right of the break only
                lo = 0.02
                ax.set_xticks([k * 10.0 ** e for e in range(-2, 3) for k in range(2, 10) if lo <= k * 10.0 ** e <= XMAX], minor=True)
                ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
                ax.tick_params(axis='x', which='minor', length=1.4, width=0.4)
            ax.set_ylim(*ylim)                                              # the same lower limit in both rows
            ax.set_ylabel(mname)                                            # which slices: the header of the group
            ax.set_xlabel('time per subject (s)')
            ax.grid(axis='y', color=LIGHT, lw=0.4); ax.set_axisbelow(True)
        b0, b1 = axs[r, 0].get_position(), axs[r, 1].get_position()         # the group's header, centred over its two panels
        fig.text((b0.x0 + b1.x1) / 2, b0.y1 + 0.025, group_header(rows), fontsize=7.5, weight='normal', ha='center', va='bottom', color='#000000')
        fig.text(b0.x0 - 0.004, b0.y1 + 0.025, f'({"ab"[r]})', fontsize=7.5, weight='bold', ha='right', va='bottom', color=INK)   # the panel letter stays at the left
    h, l = axs[0, 0].get_legend_handles_labels()
    wide = len(h) > 8                                                       # with HyperDiff: nine entries in two rows of five
    fig.legend(h[::-1], l[::-1], loc='lower center', ncol=5 if wide else 4, frameon=False, bbox_to_anchor=(0.53, -0.02),
               columnspacing=0.9 if wide else 1.2, handlelength=1.4 if wide else 1.6)
    save(fig, name)


GUIDED = {'splat': Path('runs/presentation_eval/posthoc_guided_splat'), 'knn': Path('runs/presentation_eval/posthoc_guided')}
GUIDED_NOTE = {'splat': "the forward model of the fitter's evaluator (every Gaussian splatted onto the plane)",
               'knn': "the model's own forward model (the 32 nearest Gaussians per pixel, as the training fits)"}


def collect_guided(roots=None, ho='stride2', tag=''):
    """Guided samples scored with the fitter's evaluator (scripts/eval/posthoc_guided.py: the row of step 0 of every
    subject's log_eval.csv) -> assets/results/guidance_sweep/fitter_eval_<forward model of the guidance>.json: the mean
    over the subjects that have every listed setting. Setting = gradient steps per guided sampling step (20 guided
    steps of 100). Settings that are not finished for at least 95 subjects are left out."""
    keys = ['psnr', 'ssim', 'lpips', 'psnr_holdout', 'ssim_holdout', 'lpips_holdout', 'psnr_la', 'ssim_la', 'lpips_la']
    for fm, root in (roots or GUIDED).items():
        rows = {}
        for d in sorted(root.glob('inner*')):
            for f in d.glob(f'compr_12/{SPLIT}_ho-{ho}/*/log_eval.csv'):
                t = pd.read_csv(f)
                if len(t) and t.step.iloc[0] == 0:
                    rows.setdefault(int(d.name[5:]), {})[f.parent.name] = t.iloc[0]
        rows = {k: v for k, v in rows.items() if len(v) >= 95}
        if not rows:
            continue
        common = sorted(set.intersection(*(set(v) for v in rows.values())))
        keys = [q for q in keys if all(q in rows[k][sid].index for k in rows for sid in common)]   # all slices given: no withheld ones
        out = dict(note='h2 sampled with 100 Euler steps; from t = 0.8 on every sampling step is followed by K gradient steps of size 2 on the '
                        'conditioning-slice loss at the clean estimate (guidance_sweep_clean.py inner<K>_late). Guidance and the gradient '
                        f'channels render with {GUIDED_NOTE[fm]}. Scored with the evaluator of the single-subject Gaussian fitter, as the '
                        'post-hoc fits (validation subjects, every other slice withheld)',
                   guidance_forward_model=fm, sampling_steps=100, guided_sampling_steps=20, step_size=2.0, subjects=len(common),
                   settings={str(k): dict(gradient_steps=20 * k, **{q: float(np.mean([rows[k][sid][q] for sid in common])) for q in keys})
                             for k in sorted(rows)})
        (RES / 'guidance_sweep').mkdir(parents=True, exist_ok=True)
        json.dump(out, open(RES / f'guidance_sweep/fitter_eval_{fm}{tag}.json', 'w'), indent=1)
        print('wrote', RES / f'guidance_sweep/fitter_eval_{fm}{tag}.json', out['subjects'], 'subjects, settings', sorted(rows))


PRIOR_ONLY = Path('runs/presentation_eval/posthoc_uncond')


def collect_prior_only(root=None, ho='stride2', tag=''):
    """The prior without its conditioning plus guidance (posthoc_guided.py --conditioning none: no image tokens, zeros
    in the gradient input; the given slices enter through the guidance steps only), scored like collect_guided ->
    assets/results/guidance_sweep/fitter_eval_prior_only.json. Main series: the guidance of the conditional series
    (the last 20 of 100 sampling steps, K gradient steps each; folders none_k0, none_late_k<K>), the mean over the
    subjects that have every setting. Also the check with the same budgets spread over all 100 sampling steps
    (none_const_k<K>, fewer subjects)."""
    keys = ['psnr', 'ssim', 'lpips', 'psnr_holdout', 'ssim_holdout', 'lpips_holdout', 'psnr_la', 'ssim_la', 'lpips_la']

    def rows(d):
        out = {}
        for f in d.glob(f'compr_12/{SPLIT}_ho-{ho}/*/log_eval.csv'):
            t = pd.read_csv(f)
            if len(t) and t.step.iloc[0] == 0:
                out[f.parent.name] = t.iloc[0]
        return out
    PRIOR_ONLY_ = root or PRIOR_ONLY
    if not (PRIOR_ONLY_ / 'none_k0').exists():
        return
    late = {0: rows(PRIOR_ONLY_ / 'none_k0'), **{int(d.name.rsplit('k', 1)[1]): rows(d) for d in sorted(PRIOR_ONLY_.glob('none_late_k*'))}}
    first = next((r for v in late.values() for r in v.values()), None)
    if first is None:
        return
    keys = [q for q in keys if q in first.index]                            # all slices given: no withheld metrics
    started = len(late[0])
    finite = lambda r: bool(np.isfinite(r[keys].astype(float)).all())
    diverged = {str(20 * k): sum(not finite(r) for r in v.values()) for k, v in late.items()}       # samples with non-finite scores
    late = {k: {sid: r for sid, r in v.items() if finite(r)} for k, v in late.items()}
    late = {k: v for k, v in late.items() if len(v) >= 95}
    common = sorted(set.intersection(*(set(v) for v in late.values())))
    mean = lambda r, sub: {q: float(np.mean([r[sid][q] for sid in sub])) for q in keys}
    const = {int(d.name.rsplit('k', 1)[1]): rows(d) for d in sorted(PRIOR_ONLY_.glob('none_const_k*'))}
    cc = sorted(set.intersection(*(set(v) for v in const.values()))) if const else []
    out = dict(note='h2 sampled with 100 Euler steps WITHOUT its conditioning (no image tokens, zeros in the gradient input channels); the given '
                    'slices enter only through guidance: from t = 0.8 on every sampling step is followed by K gradient steps of size 2 on the '
                    'given-slice loss at the clean estimate, rendered with the forward model of the fitter\'s evaluator. The model was trained '
                    'with its conditioning always present (cfg_dropout = 0). Scored with the evaluator of the single-subject Gaussian fitter '
                    '(validation subjects, every other slice withheld). Subjects whose guided sample could not be scored at every budget are '
                    'left out of all of them.',
               sampling_steps=100, guided_sampling_steps=20, step_size=2.0, subjects=len(common), subjects_started=started,
               diverged_per_gradient_steps=diverged,
               settings={str(k): dict(gradient_steps=20 * k, **mean(late[k], common)) for k in sorted(late)},
               whole_path=dict(note='the same budgets spread over all 100 sampling steps (K gradient steps after each)', subjects=len(cc),
                               settings={str(k): dict(gradient_steps=100 * k, **mean(const[k], cc)) for k in sorted(const)}))
    (RES / 'guidance_sweep').mkdir(parents=True, exist_ok=True)
    json.dump(out, open(RES / f'guidance_sweep/fitter_eval_prior_only{tag}.json', 'w'), indent=1)
    print('wrote', RES / f'guidance_sweep/fitter_eval_prior_only{tag}.json', out['subjects'], 'of', started, 'subjects, settings', sorted(late))


POSTHOC_TWO = False      # post-hoc fitting figure: two groups, (a) observed and (b) withheld slices, each with PSNR and LPIPS and the
                         # slice group as a centred header (as the time figure); False: four panels with the long-axis views


def posthoc_fit():
    c, _ = a6000(curves())
    pm, ps = posthoc_of(c)
    gf = RES / 'guidance_sweep/fitter_eval_splat.json'                    # guidance with the evaluator's forward model
    gd = json.load(open(gf)) if gf.exists() else None
    pf = RES / 'guidance_sweep/fitter_eval_prior_only.json'              # the same guidance on the prior without its conditioning
    po = json.load(open(pf)) if pf.exists() else None
    xs = lambda s: np.where(s <= 0, 0.5, s)

    def draw(ax, k, c=c, gd=gd, po=po):
        for m in MORDER + [pm]:
            t = c[c.method == m].sort_values('step')
            t = t[t.n_subjects >= 0.9 * t.n_subjects.max()]
            if m == pm:
                ax.plot(xs(t.step.values), t[k].values, color=BLUE, lw=1.6, label=f'Ours ({ps} steps) + Gaussian fitting', zorder=4)
                ax.plot([0.5], [t[k].values[0]], marker='o', ms=3.6, color=BLUE, mec='white', mew=0.6, zorder=5)
            else:
                ax.plot(xs(t.step.values), t[k].values, color=P.MCOL[m], lw=0.9, label=MLAB[m])
        if gd is not None:                                                  # guidance during sampling: total gradient steps on the observed slices
            st = sorted(gd['settings'].values(), key=lambda r: r['gradient_steps'])
            gx = xs(np.array([r['gradient_steps'] for r in st], float))
            ax.plot(gx, [r[k] for r in st], color=DARK, lw=1.2, ls=(0, (3, 1.5)), marker='D', ms=2.6, mec='white', mew=0.5,
                    label=f"Ours ({gd['sampling_steps']} steps) + guidance", zorder=6)
        if po is not None:
            st = sorted(po['settings'].values(), key=lambda r: r['gradient_steps'])
            ax.plot(xs(np.array([r['gradient_steps'] for r in st], float)), [r[k] for r in st], color=GREY, lw=1.2, ls=(0, (3, 1.5)), marker='D',
                    ms=2.6, mec='white', mew=0.5, label='Prior only + guidance (DPS)', zorder=5)
        ax.set_xscale('log'); ax.set_xlim(0.4, 12000)
        ax.set_xticks([0.5, 10, 100, 1000, 10000]); ax.set_xticklabels(['0', '10', '100', '1k', '10k']); ax.minorticks_off()
        ax.set_xticks([1] + [k_ * 10 ** e for e in range(4) for k_ in range(2, 10)], minor=True)   # the marks of a log axis, as in the time figure
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.tick_params(axis='x', which='minor', length=1.4, width=0.4)
        ax.set_xlabel('gradient steps')

    if POSTHOC_TWO:                                                         # (a) observed: PSNR, LPIPS | gap | (b) withheld: PSNR, LPIPS
        fig = plt.figure(figsize=(W, 1.75))
        outer = fig.add_gridspec(1, 2, wspace=0.2, left=0.07, right=0.995, top=0.9, bottom=0.36)
        axs = np.array([[fig.add_subplot(g) for g in outer[0, q].subgridspec(1, 2, wspace=0.5)] for q in range(2)])
        obs = obs_all_data()
        for r, (suffix, rows) in enumerate((('', 'all slices' if obs else 'observed slices'), ('_holdout', 'withheld slices'))):
            for j, (mk, mname) in enumerate((('psnr', 'PSNR (dB)'), ('lpips', 'LPIPS'))):
                ax = axs[r, j]
                if r == 0 and obs:                                          # all slices given
                    draw(ax, mk + suffix, c=obs['c'], gd=obs['gd'], po=obs['po'])
                else:
                    draw(ax, mk + suffix)
                ax.set_ylabel(mname)
                ax.grid(axis='y', color=LIGHT, lw=0.4); ax.set_axisbelow(True)
            b0, b1 = axs[r, 0].get_position(), axs[r, 1].get_position()     # the group's header, centred over its two panels
            fig.text((b0.x0 + b1.x1) / 2, b0.y1 + 0.025, group_header(rows), fontsize=7.5, weight='normal', ha='center', va='bottom', color='#000000')
            fig.text(b0.x0 - 0.004, b0.y1 + 0.025, f'({"ab"[r]})', fontsize=7.5, weight='bold', ha='right', va='bottom', color=INK)
        ax0 = axs[0, 0]
    else:
        panels = [('psnr', 'PSNR (dB), observed slices'), ('psnr_holdout', 'PSNR (dB), withheld slices'), ('lpips_holdout', 'LPIPS, withheld slices'),
                  ('psnr_la', 'PSNR (dB), long-axis views')]
        fig, axs = plt.subplots(1, 4, figsize=(W, 1.75))
        for j, (ax, (k, name)) in enumerate(zip(axs, panels)):
            draw(ax, k); ax.set_ylabel(name); panel(ax, j)
        ax0 = axs[0]
    h, l = ax0.get_legend_handles_labels()
    first = [n for n in l if n.startswith('Ours')][::-1] + [n for n in l if n.startswith('Prior only')]     # ours, then the prior alone, then the baselines
    o = [l.index(n) for n in first + [n for n in l if n not in first]]
    if POSTHOC_TWO:
        fig.legend([h[i] for i in o], [l[i] for i in o], loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.53, -0.02), columnspacing=1.2,
                   handlelength=2.0)
    else:
        fig.legend([h[i] for i in o], [l[i] for i in o], loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.19), columnspacing=1.2,
                   handlelength=2.0)
        fig.tight_layout(w_pad=0.6)
    save(fig, 'posthoc_fit')


POSTHOC = {5: 'posthoc5', 10: 'posthoc10', 25: 'posthoc25', 50: 'posthoc', 100: 'posthoc100'}     # sampling steps of the start -> folder


def collect_posthoc_steps():
    """The post-hoc Gaussian fit started from the prior's sample with 5 ... 100 sampling steps (scripts/eval/
    posthoc_fit.py --sample-steps; POSTHOC_ROOT/<folder>): per fitting step the mean over the subjects of every
    subject's log_eval.csv -> RES/BASESET/posthoc_steps_curves.csv. Only starts that are finished for at least 95
    subjects, and only the subjects that every such start has. (Restored 2026-12-11: deleted by mistake with the
    rewrite of posthoc_fit on 2026-12-10.)"""
    logs = {}
    for n, folder in POSTHOC.items():
        d = POSTHOC_ROOT / folder / f'compr_12/{SPLIT}_ho-stride2'
        sub = {q.parent.name: q.parent / 'log_eval.csv' for q in d.glob('*/DONE')}
        if len(sub) >= 95:
            logs[n] = sub
    if not logs:
        return
    common = sorted(set.intersection(*(set(v) for v in logs.values())))
    rows = []
    for n, sub in logs.items():
        t = pd.concat([pd.read_csv(sub[sid]).assign(subject=sid) for sid in common])
        m = t.groupby('step').mean(numeric_only=True).reset_index()
        m.insert(0, 'n_subjects', t.groupby('step').subject.nunique().values); m.insert(0, 'sample_steps', n)
        rows.append(m)
    o = RES / BASESET / 'posthoc_steps_curves.csv'
    pd.concat(rows).round(5).to_csv(o, index=False)
    print('wrote', o, {n: len(v) for n, v in logs.items()}, 'common subjects', len(common))


def posthoc_steps():
    """The post-hoc fit against the time per subject, for starts with 5 (the default), 10, 25, 50 and 100 sampling steps.
    Time on one RTX A6000 = the measured sampling time of the start (h2_test/timing.json) + the fitting steps at the
    fitter's measured rate (the A6000 curve of the 5-step fit, as posthoc_time); the fit itself is the same for every start."""
    f = RES / BASESET / 'posthoc_steps_curves.csv'
    if not f.exists():
        return
    c = pd.read_csv(f)
    c = c[c.n_subjects >= 0.9 * c.n_subjects.max()]
    tm = json.load(open(RES / 'h2_test/timing.json'))['time_s']                # seconds to draw a sample with N steps
    ph = a6000(curves())[0]
    ph = ph[ph.method == 'h2_posthoc5'].sort_values('step')
    st_, sec_ = ph.step.to_numpy(float), ph.train_seconds.to_numpy(float)
    rate = (sec_[-1] - sec_[st_ == 8][0]) / (st_[-1] - 8)                       # seconds per fitting step
    panels = [('psnr', 'PSNR (dB), observed slices'), ('psnr_holdout', 'PSNR (dB), withheld slices'), ('lpips_holdout', 'LPIPS, withheld slices'),
              ('psnr_la', 'PSNR (dB), long-axis views')]
    ns = sorted(c.sample_steps.unique())
    ramp = dict(zip(ns, ['#08315C', '#0E5FA6', '#2F86CF', '#6FAEE0', '#A6CEEF']))  # one blue: the default (5 steps) darkest, lighter with more steps
    def draw(ax, k):
        for n in ns[::-1]:                                                  # the default (5 steps) last: the thick line on top
            t = c[c.sample_steps == n].sort_values('step')
            col, lw, z = ramp[n], (2.0 if n == 5 else 1.0), (5 if n == 5 else 3)
            sec = tm[str(n)] + rate * t.step.values
            ax.plot(sec, t[k].values, color=col, lw=lw, zorder=z, label=f'{n}' + (' (default)' if n == 5 else ''))
            ax.plot([sec[0]], [t[k].values[0]], marker='o', ms=3.4 if n == 5 else 2.6, color=col, mec='white', mew=0.5, zorder=z + 1)
        ax.set_xscale('log'); ax.set_xlim(0.1, 130)                          # up to 100 s, as the time figure
        ax.set_xticks([0.1, 1, 10, 100]); ax.set_xticklabels(['0.1', '1', '10', '100']); ax.minorticks_off()
        ax.set_xticks([k_ * 10.0 ** e for e in range(-1, 2) for k_ in range(2, 10)], minor=True)   # the marks of a log axis
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.tick_params(axis='x', which='minor', length=1.4, width=0.4)
        ax.set_xlabel('time per subject (s)')

    if POSTHOC_TWO:                                                         # (a) observed: PSNR, LPIPS | gap | (b) withheld: PSNR, LPIPS
        fig = plt.figure(figsize=(W, 1.75))
        outer = fig.add_gridspec(1, 2, wspace=0.2, left=0.07, right=0.995, top=0.9, bottom=0.2)
        axs = np.array([[fig.add_subplot(g) for g in outer[0, q].subgridspec(1, 2, wspace=0.5)] for q in range(2)])
        for r, (suffix, rows) in enumerate((('', 'observed slices'), ('_holdout', 'withheld slices'))):
            for j, (mk, mname) in enumerate((('psnr', 'PSNR (dB)'), ('lpips', 'LPIPS'))):
                ax = axs[r, j]; draw(ax, mk + suffix); ax.set_ylabel(mname)
                ax.grid(axis='y', color=LIGHT, lw=0.4); ax.set_axisbelow(True)
            b0, b1 = axs[r, 0].get_position(), axs[r, 1].get_position()     # the group's header, centred over its two panels
            fig.text((b0.x0 + b1.x1) / 2, b0.y1 + 0.025, group_header(rows), fontsize=7.5, weight='normal', ha='center', va='bottom', color='#000000')
            fig.text(b0.x0 - 0.004, b0.y1 + 0.025, f'({"ab"[r]})', fontsize=7.5, weight='bold', ha='right', va='bottom', color=INK)
        ax0 = axs[0, 0]
    else:
        fig, axs = plt.subplots(1, 4, figsize=(W, 1.75))
        for j, (ax, (k, name)) in enumerate(zip(axs, panels)):
            draw(ax, k); ax.set_ylabel(name); panel(ax, j)
        ax0 = axs[0]
        fig.tight_layout(w_pad=0.6)
    h, l = ax0.get_legend_handles_labels()
    order = np.argsort([int(q.split()[0]) for q in l])
    leg = fig.legend([h[i] for i in order], [l[i] for i in order], loc='upper center', ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.0),
                     columnspacing=1.4, handlelength=1.6, title='Ours + Gaussian fitting: sampling steps of the sample the fit starts from',
                     title_fontsize=6.5)
    leg.get_title().set_color(INK)
    save(fig, 'posthoc_steps')


def weights():
    d = json.load(open(RES / 'render_weight/render_weight.json'))
    sweep = [(r, lab) for r, lab, x in P.PD_RUNS if r in d and x == int(x)]
    extra = [(r, lab) for r, lab, x in P.PD_RUNS if r in d and x != int(x)]
    return d, sweep, extra


def plane(ax, d, sweep, extra, key, name):
    xs = [d[r]['psnr_holdout'] for r, _ in sweep]; ys = [d[r][key] for r, _ in sweep]
    ax.plot(xs, ys, color=BLUE, lw=1.1, marker='o', ms=4, mec='white', mew=0.6, zorder=3)
    off = ({'0': (5, -2), '5': (5, 2), '12.5': (5, 1), '25': (-6, -9), '50': (5, -3)} if key.startswith('lpips') else
           {'0': (5, -2), '5': (5, -7), '12.5': (-5, 2), '25': (5, -7), '50': (-5, 2), '75': (5, -7), '150': (-5, 2)})
    for (r, lab), x, y in zip(sweep, xs, ys):
        o = off.get(lab, (5, -7))
        ax.annotate(lab, (x, y), textcoords='offset points', xytext=o, fontsize=6, color=BLUE, ha='left' if o[0] > 0 else 'right')
    for (r, lab), mk in zip(extra, ('D', 's')):
        ax.plot([d[r]['psnr_holdout']], [d[r][key]], ls='', marker=mk, ms=3.6, color=DARK, mec='white', mew=0.6, zorder=3,
                label=lab.replace('\n', ' ').replace('50 + ', '50 + '))
    ax.set_xlabel('PSNR (dB), withheld slices'); ax.set_ylabel(f'{name}, withheld slices'); ax.invert_yaxis()


PD_BLUE, PD_GREEN, PD_AMBER = '#0065BD', '#2A9D7F', '#F2A21E'          # sample / ours / mean in Fig. 1 (c) (assets/figure1/build.py)
PD_RED, PD_NO, PD_GAP = '#D9908C', '#F8ECEB', '#DDE9F6'                 # schematic true trade-off (a soft red); region below it; region up to our curve
PD_OTHERS = []           # (perception, distortion x 1e-3) of every other evaluated method: the schematic must lie below all of them and their mixtures
PD_FLOOR = 0.82          # schematic: where the true trade-off levels off, as a fraction of sigma-hat^2 (an upper bound of the true floor)
PD_SHOWN = []            # zoomed-out view: other methods drawn as points, dicts(name, x, y, color, marker, off=(dx, dy), ha)
PD_STYLE = 'curve'       # schematic: 'curve' = a drawn trade-off curve with regions; 'hint' = no curve: a red tint fading in towards zero
                         # error on both axes, and two dashed lines that do not meet: sigma-hat^2 and the best perception measured
PD_YCAP = None           # zoomed-out view: a method above this distortion (x 1e-3) is drawn at the top edge with an arrow and its value
PD_BAND = 0.10           # 'hint': the share of each axis that lies beyond the dashed line (the red band)
PD_BEST_P = None         # 'hint': where the 'best perception' line stands; None = the lowest value of OUR models (sweep and final model),
                         # 'all' = the lowest value of any evaluated method (PD_OTHERS included), or a number (candidate: the lowest LPIPS
                         # of our models on the slices they are GIVEN, 0.076 -- nothing measured on withheld slices lies left of it)
SIGMA2 = None            # x 1e-3: a tighter bound on the irreducible term than the smallest remainder of the plotted sweep, if known
PERCEPTION = 'fid'       # the perception measure of panel (a) in the default file (the other one gets a suffix)
PD_SCHEMATIC = False     # panel (a): also the schematic true trade-off (red) with the regions below it and up to our curve


def faded_dashes(ax, solid, gone, opaque=0.4, dash=(1.8, 0.9), color=None, lw=0.6, zorder=1):
    """A dashed line (dash lengths in points, as ls=(0, (3, 1.5)) at lw 0.6) from the data point solid to the data point gone whose
    opacity falls smoothly to zero towards gone; the first `opaque` fraction of its length is fully opaque. The axis limits
    must be final."""
    from matplotlib.collections import LineCollection
    from matplotlib.colors import to_rgb
    ax.figure.canvas.draw()
    bb, (x0, x1), (y0, y1) = ax.get_window_extent(), ax.get_xlim(), ax.get_ylim()
    k = 72 / ax.figure.dpi
    a, b = np.array(solid, float), np.array(gone, float)
    L = np.hypot((b[0] - a[0]) * bb.width / (x1 - x0) * k, (b[1] - a[1]) * bb.height / (y1 - y0) * k)   # length in points
    segs, cols, rgb = [], [], to_rgb(color or INK)
    for s0 in np.arange(0, L, sum(dash)):
        t0, t1 = s0 / L, min(s0 + dash[0], L) / L
        u = min((1 - (t0 + t1) / 2) / (1 - opaque), 1.0)                         # 0 at the end that is gone, 1 where the line is opaque
        segs.append([a + (b - a) * t0, a + (b - a) * t1]); cols.append((*rgb, u * u * (3 - 2 * u)))
    ax.add_collection(LineCollection(segs, colors=cols, linewidths=lw, zorder=zorder, capstyle='butt'), autolim=False)


def pd_plane(ax, d, v, sweep, key='fid_holdout', name='FID', ours=None, schematic=None, shown=None):
    """The weight sweep in the perception-distortion plane, drawn like panel (c) of Fig. 1: distortion upwards (the squared
    error of a sample per voxel, the bar heights of panel (c) here), perception to the right, better towards the origin on
    both axes. Dashed: the empirical bound on the irreducible error (sigma^2: SIGMA2, else the smallest remainder) and
    twice that, the error of an exact posterior sample. ours (default OURS_WEIGHT): the label highlighted in green with
    markers from blue over green to amber; None: no highlight, one blue from light to dark with the weight.
    schematic (default PD_SCHEMATIC): a SCHEMATIC true trade-off in red -- a convex decreasing curve left of and below every
    measured point that levels off at sigma^2; its position is not measured -- with the region below it ("impossible")
    and the region between it and the curve of the trained models ("modeling error") shaded."""
    from matplotlib.colors import LinearSegmentedColormap
    ours = OURS_WEIGHT if ours is None else ours
    schematic = PD_SCHEMATIC if schematic is None else schematic
    # runs that are still training (label ending in *): hollow markers joined by a dotted line, outside the curve of the sweep
    late = [(r, lab) for r, lab in sweep if lab.endswith('*')]
    sweep = [(r, lab) for r, lab in sweep if not lab.endswith('*')]
    lx = np.array([d[r][key] for r, _ in late]); ly = np.array([v[l]['mse'] for _, l in late]) * 1e3
    labs = [lab for _, lab in sweep]
    xs = np.array([d[r][key] for r, _ in sweep]); ys = np.array([v[l]['mse'] for l in labs]) * 1e3
    s2 = SIGMA2 if SIGMA2 is not None else min(v[l]['rest'] for l in labs + [l for _, l in late]) * 1e3
    n = len(labs)
    if ours in labs:
        io = labs.index(ours)
        cmap = (LinearSegmentedColormap.from_list('pd', [(0.0, PD_BLUE), (io / (n - 1), PD_GREEN), (1.0, PD_AMBER)]) if 0 < io < n - 1 else
                LinearSegmentedColormap.from_list('pd', [(0.0, PD_BLUE), (1.0, PD_GREEN)] if io else [(0.0, PD_GREEN), (1.0, PD_AMBER)]))   # ours at an end of the sweep
    else:
        cmap = LinearSegmentedColormap.from_list('pd', [BLUE, BLUE])              # no model singled out: the blue of panels (b) and (c)
    shown = shown or []                                                     # other methods as points: the view widens to hold them
    cap = lambda y: min(y, PD_YCAP) if PD_YCAP is not None else y           # an outlier does not set the range
    ax_, ay_ = np.concatenate([xs, lx, [q['x'] for q in shown]]), np.concatenate([ys, ly, [cap(q['y']) for q in shown]])
    px, py = ax_.max() - ax_.min(), ay_.max() - s2
    ax.set_xlim(ax_.min() - (0.12 if shown else 0.36) * px, ax_.max() + (0.06 if shown else 0.18 if len(late) else 0.10) * px)
    hint = bool(schematic) and PD_STYLE == 'hint'
    ax.set_ylim(0 if shown or hint else s2 - (0.36 if schematic else 0.10) * py, ay_.max() + 0.08 * py)   # schematic: room for two names below the curve
    if hint:                                                                # the window: a band beyond each dashed line, not all the way to zero
        mine = list(zip(ax_, ay_))[:len(xs) + len(lx)] + [(q['x'], q['y']) for q in shown if q.get('ours')]
        xb = min(mine)[0] if PD_BEST_P is None else min([ax_.min()] + [q[0] for q in PD_OTHERS]) if PD_BEST_P == 'all' else PD_BEST_P
        x_all = min([ax_.min(), xb] + [q[0] for q in PD_OTHERS])            # where the tint ends: left of every measured point and never past the line
        x1_, y1_ = ax_.max() + 0.035 * ax_.max(), ax.get_ylim()[1]
        ax.set_xlim(max(0.0, x_all - PD_BAND / (1 - PD_BAND) * (x1_ - x_all)), x1_)
        ax.set_ylim(max(0.0, s2 - PD_BAND / (1 - PD_BAND) * (y1_ - s2)), y1_)
    if hint:
        # No curve is assumed. Beyond the two dashed lines nothing is attainable and how far that reaches is not known: a red
        # tint that is strongest at the edges of the window and fades out -- upwards until sigma-hat^2 (nothing measured lies
        # below it), to the right until the best-perception line, but never past the lowest LPIPS of ANY evaluated method
        # (PD_OTHERS included), so that no measured point lies in the tint.
        from matplotlib.colors import to_rgb
        (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
        rgb, amax, g = to_rgb('#D9807B'), 0.60, np.linspace(1.0, 0.0, 256) ** 1.4
        im = np.zeros((256, 2, 4)); im[..., :3] = rgb; im[..., 3] = amax * g[:, None]
        ax.imshow(im, extent=(x0, x1, y0, s2), origin='lower', aspect='auto', zorder=0.3, interpolation='bilinear')              # towards D = 0
        im = np.zeros((2, 256, 4)); im[..., :3] = rgb; im[..., 3] = amax * g[None, :]
        ax.imshow(im, extent=(x0, x_all, y0, y1), origin='lower', aspect='auto', zorder=0.3, interpolation='bilinear')           # towards LPIPS = 0
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
        ax.text(x0 + 0.035 * (x1 - x0), y0 + 0.035 * (y1 - y0), 'impossible', color='#A8504C', fontsize=6, ha='left', va='bottom')
        # The two dashed lines: sigma-hat^2 and the best perception of our models. Each is opaque at its far
        # end (the top of the vertical one, the right of the horizontal one) and fades out towards the range our models cover
        # (zero opacity at their highest distortion / their highest perception value), so the lines do not meet and no corner
        # or curve is implied where the models lie.
        y_from, h_from = max(q[1] for q in mine), max(q[0] for q in mine)
        faded_dashes(ax, (xb, y1), (xb, y_from))
        ax.annotate('best perception', xy=(xb, 1), xycoords=('data', 'axes fraction'), xytext=(3, -2.5), textcoords='offset points',
                    ha='left', va='top', fontsize=5.8, color=INK)
    elif schematic:
        (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
        # What is known: the true trade-off is convex and non-increasing, lies on or below every measured point and every
        # mixture of two methods (the lower convex hull of all of them, other methods included: PD_OTHERS), and levels off at a
        # floor that is at most sigma-hat^2. The curve drawn is one such curve: an exponential from a fraction of the hull at
        # the left edge of the panel down to PD_FLOOR x sigma-hat^2. Its position is NOT measured.
        allp = np.array(sorted(list(zip(ax_, ay_)) + [tuple(q) for q in PD_OTHERS]))
        ax_, ay_ = np.concatenate([xs, lx]), np.concatenate([ys, ly])
        hull = []
        for q in allp:                                                           # lower-left convex hull, non-increasing
            if hull and q[1] >= hull[-1][1]:
                continue
            while len(hull) >= 2 and (hull[-1][1] - hull[-2][1]) * (q[0] - hull[-2][0]) >= (q[1] - hull[-2][1]) * (hull[-1][0] - hull[-2][0]):
                hull.pop()
            hull.append(q)
        hull = np.array(hull)
        H = lambda P: np.interp(P, hull[:, 0], hull[:, 1], left=np.inf)          # nothing measured left of the hull: no constraint there
        fl = PD_FLOOR * s2
        d_left = fl + 0.72 * (min(H(x0), y1 + (y1 - y0)) - fl) if np.isfinite(H(x0)) else y1 + (y1 - y0)
        kn = hull[hull[:, 0] > x0]                                               # the fastest decay still needed: below every hull vertex in view
        tau = min([0.30 * (xs.max() - xs.min())] + [(q[0] - x0) / np.log((d_left - fl) / (0.80 * (q[1] - fl))) for q in kn if 0.80 * (q[1] - fl) < d_left - fl])
        red = lambda P: fl + (d_left - fl) * np.exp(-(np.asarray(P, float) - x0) / tau)
        red_inv = lambda D: np.where(np.asarray(D, float) >= d_left, x0, x0 - tau * np.log(np.clip((np.asarray(D, float) - fl) / (d_left - fl), 1e-9, 1.0)))
        P = np.linspace(x0, x1, 400)
        assert (red(P) < np.minimum(H(P), 1e9)).all() and all(red(q[0]) < q[1] for q in allp if x0 <= q[0] <= x1), 'the schematic must lie below every measured point'
        ax.fill_between(P, y0, np.minimum(red(P), y1), color=PD_NO, lw=0, zorder=0.5)   # below the true trade-off
        D = np.linspace(ys.min(), min(ys.max(), y1), 200)
        ax.fill_betweenx(D, red_inv(D), np.interp(D, ys[::-1], xs[::-1]), color=PD_GAP, lw=0, zorder=0.6)   # up to the trained models: left of their curve
        ax.fill_between(P, red(P), ys.min(), where=red(P) < ys.min(), color=PD_GAP, lw=0, zorder=0.6)        # ... and below their lowest distortion
        ax.plot(P, red(P), color=PD_RED, lw=1.2, zorder=1.5)
        # the three names, written where they belong: under the flat part of the curve, in the region below it, and in the band
        xc = x0 + 0.62 * (x1 - x0)
        ax.text(xc, fl - 0.022 * (y1 - y0), 'true trade-off (schematic)', color='#B8605C', fontsize=5.6, ha='center', va='top')
        ax.text(xc, y0 + 0.28 * (fl - y0), 'impossible', color='#B8605C', fontsize=5.8, ha='center', va='center')
        yb = ys.max() - 0.30 * (ys.max() - ys.min())
        ax.text((float(red_inv(yb)) + np.interp(yb, ys[::-1], xs[::-1])) / 2, yb, 'modeling\nerror', color='#3A6EA5', fontsize=5.4, ha='center',
                va='center', linespacing=0.95)
    for yv, t in ((s2, r'$\hat{\sigma}^2$'),) + (() if hint else ((2 * s2, r'$2\hat{\sigma}^2$'),)):
        if hint:
            faded_dashes(ax, (ax.get_xlim()[1], yv), (h_from, yv))
        else:
            ax.axhline(yv, color=INK if schematic else LIGHTBLUE, lw=0.6 if schematic else 0.7, ls=(0, (3, 1.5)) if schematic else (0, (4, 3)), zorder=1)   # schematic: as the bound in panel (c)
        if schematic:                                                       # the plane is full: the names of the two levels right of it
            ax.annotate(t, xy=(1, yv), xycoords=('axes fraction', 'data'), xytext=(2.5, 0), textcoords='offset points', ha='left', va='center',
                        fontsize=6.5, color=INK, annotation_clip=False)
        else:
            ax.text(ax.get_xlim()[1], yv, t + ' ', ha='right', va='bottom', fontsize=6.5, color=INK)
    ax.plot(xs, ys, color=DARK if ours in labs else BLUE, lw=1.3, zorder=2)
    # labels: left of the points up to the leftmost one (the turn of the curve, if any), right of the points after it;
    # the left ones are spread upwards where the points are closer than a line of text, with a thin leader
    ax.figure.canvas.draw()
    ppy = ax.get_window_extent().height / (ax.get_ylim()[1] - ax.get_ylim()[0]) * 72 / ax.figure.dpi   # points per unit of y
    turn, off, prev, prev_r = int(np.argmin(xs)), {}, None, None
    for i in np.argsort(ys):
        if i > turn and i == n - 1:                                              # the end of the lower branch: below it
            off[i] = (6, -7); continue
        if i > turn:                                                             # the lower branch: right of the points, above the line
            want = ys[i] * ppy + 5.0
            want = want if prev_r is None else max(want, prev_r + 7.2)
            off[i], prev_r = (7, want - ys[i] * ppy), want; continue
        want = ys[i] * ppy + 1.5
        want = want if prev is None else max(want, prev + 7.2)
        off[i], prev = (-6, want - ys[i] * ppy), want
    from matplotlib import patheffects
    halo = [patheffects.withStroke(linewidth=1.6, foreground='white')] if shown else None
    for q in shown:                                                         # the other methods, named at their points
        if PD_YCAP is not None and q['y'] > PD_YCAP:                        # off the top: an arrow at the edge, the value in the name
            ax.plot([q['x']], [PD_YCAP], ls='', marker=r'$\uparrow$', ms=6, color=q.get('color', GREY), zorder=3.5)
            q = dict(q, y=PD_YCAP, name=f"{q['name']} (D = {q['y']:.1f})")
        else:
            ax.plot([q['x']], [q['y']], ls='', marker=q.get('marker', 'D'), ms=3.6, color=q.get('color', GREY), mec='white', mew=0.5, zorder=3.5)
        ax.annotate(q['name'], (q['x'], q['y']), textcoords='offset points', xytext=q.get('off', (5, 0)), fontsize=5.6, color=INK,
                    ha=q.get('ha', 'left'), va='center', linespacing=0.95,
                    arrowprops=dict(arrowstyle='-', lw=0.35, color='#8C8C8C', shrinkA=0.5, shrinkB=2.5, relpos=q.get('relpos', (0.5, 0.5))) if q.get('leader') else None)
    for i, (x, y, lab) in enumerate(zip(xs, ys, labs)):
        c = cmap(i / (n - 1)); o = off[i]
        ax.plot([x], [y], ls='', marker='o', ms=3.6 if shown else 4.8, color=c, mec='white', mew=0.7, zorder=3)
        if shown and i not in (0, n - 1):                                    # zoomed out: only the two ends of the sweep are named
            continue
        if shown:
            lab, o = rf'$\alpha{{=}}{lab}$', ((-5, -3) if i == 0 else (6, 3))   # start: left of and below the point; end: right of it
        ax.annotate(lab + (' (ours)' if lab == ours else ''), (x, y), textcoords='offset points', xytext=o, fontsize=6,
                    color=c if lab == ours else INK, weight='bold' if lab == ours else 'normal', ha='right' if o[0] < 0 else 'left',
                    va='baseline' if o == (6, -7) else 'center', path_effects=halo,
                    arrowprops=dict(arrowstyle='-', lw=0.35, color='#8C8C8C', shrinkA=0.5, shrinkB=2.5) if o[1] > 4 else None)
    if len(late):
        ax.plot(np.r_[xs[-1], lx], np.r_[ys[-1], ly], color=DARK if ours in labs else BLUE, lw=0.8, ls=(0, (1, 1.6)), zorder=2)
        for x, y, (_, lab) in zip(lx, ly, late):
            ax.plot([x], [y], ls='', marker='o', ms=4.4, mfc='white', mec=PD_AMBER if ours in labs else BLUE, mew=1.0, zorder=3)
            if shown and (x, y) == (lx[-1], ly[-1]):
                ax.annotate(rf"$\alpha{{=}}{lab.rstrip('*')}$*", (x, y), textcoords='offset points', xytext=(5, 3), fontsize=6, color=INK, ha='left', va='center')
            elif not shown:
                ax.annotate(lab, (x, y), textcoords='offset points', xytext=(0, -5), fontsize=6, color=INK, ha='center', va='top')   # below: clear of the dashed levels
    for m, xy in (('>', (1, 0)), ('^', (0, 1))):                                 # arrowheads on the axes, as in Fig. 1 (c)
        ax.plot(*xy, marker=m, ms=3.2, color=INK, transform=ax.transAxes, clip_on=False, zorder=5)
    # axis names in bold with the direction that is better, towards the origin on both, as in Fig. 1 (c)
    ax.set_xlabel(f'Perception P: {name}', weight='bold'); ax.xaxis.set_label_coords(0.64 if len(name) < 4 else 0.68, -0.14)   # clear of 'better'
    ax.text(0.02, -0.14, r'$\leftarrow$ better', transform=ax.transAxes, ha='left', va='top', fontsize=6.5)
    ax.set_ylabel('Distortion D: MSE', weight='bold'); ax.yaxis.set_label_coords(-0.17 if ax.get_position().width < 0.35 else -0.12, 0.66)   # squared error of a sample per voxel, as panel (c)
    ax.text(-0.17 if ax.get_position().width < 0.35 else -0.12, 0.0, r'$\leftarrow$ better', transform=ax.transAxes, ha='right', va='bottom', rotation=90, fontsize=6.5)
    if hint:                                                                # above the axis: inside, the top left corner holds the line and its name
        from matplotlib.ticker import MultipleLocator
        ax.text(0.03, 1.02, r'$\times10^{-3}$', transform=ax.transAxes, ha='left', va='bottom', fontsize=6)
        ax.xaxis.set_major_locator(MultipleLocator(0.1))
    else:
        ax.text(0.04, 0.99, r'$\times10^{-3}$', transform=ax.transAxes, ha='left', va='center', fontsize=6)
    ax.grid(False)


VT_PANELS = ('plane', 'variance', 'bars')   # the panels of the weight-sweep figure, in order; the final paper figure drops 'variance'


def variability_tradeoff(perception=None, grid=None):
    """The weight sweep. 'plane': perception against distortion, one point per rendering-loss weight (pd_plane); 'variance':
    the spread between samples against the weight; 'bars': the error of a sample split into variance and remainder.
    VT_PANELS chooses the panels; they all have one size. grid: the image grid of the sweep (a PNG drawn for the full figure
    width, scripts/eval/paper_qualitative.py --mode weights) placed below the panels as the next letter; the figure is then
    saved as variability_combined."""
    d, sweep, extra = weights()
    perception = perception or PERCEPTION
    shown = PD_SHOWN if perception == PERCEPTION else None
    n3 = len(VT_PANELS) == 3
    h_top = 2.2 if shown and n3 else 2.1 if shown else 1.95                 # other methods in the plane: more height
    if grid is not None:
        gim = plt.imread(grid); h_grid, gap = W * gim.shape[0] / gim.shape[1], -0.03   # the layout pads the panels already
    fig, axs = plt.subplots(1, len(VT_PANELS), figsize=(W, h_top + (h_grid + gap if grid is not None else 0)))
    labs = [lab for _, lab in sweep]
    v = json.load(open(RES / 'render_weight/variance_decomposition.json'))  # scripts/eval/variance_decomposition.py
    key, name = {'fid': ('fid_holdout', 'FID'), 'lpips': ('lpips_holdout', 'LPIPS')}[perception]
    var = np.array([v[l]['var'] for l in labs]) * 1e3; rest = np.array([v[l]['rest'] for l in labs]) * 1e3
    x = np.arange(len(labs))
    fin = np.array([not l.endswith('*') for l in labs])                     # False: still training, interim checkpoint
    tilt = lambda a: plt.setp(a.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor') if len(labs) > 7 and n3 else None   # more labels than fit side by side
    for j, (ax, what) in enumerate(zip(np.atleast_1d(axs), VT_PANELS)):
        if what == 'plane':                                                 # the perception-distortion plane, as Fig. 1 (c)
            pd_plane(ax, d, v, sweep, key, name, schematic=PD_SCHEMATIC and perception == PERCEPTION, shown=shown)
            panel(ax, j, None)
        elif what == 'variance':                                            # the variance term of the decomposition
            ax.plot(x[fin], var[fin], color=BLUE, marker='o', ms=4, mec='white', mew=0.6)
            if not fin.all():
                k0 = np.flatnonzero(fin)[-1]
                ax.plot(x[k0:], var[k0:], color=BLUE, lw=0.8, ls=(0, (1, 1.6)), zorder=1)
                ax.plot(x[~fin], var[~fin], ls='', marker='o', ms=4, mfc='white', mec=BLUE, mew=1.0)
            ax.set_xticks(x); ax.set_xticklabels(labs); ax.set_ylim(0, None); tilt(ax)
            ax.set_xlabel('rendering-loss weight $\\alpha$'); ax.set_ylabel('variance $\\frac{1}{|V|}\\mathrm{tr}\\,\\hat{\\mathbf{C}}$ ($10^{-3}$)'); panel(ax, j)
        else:                                                               # the error of a sample = variance + (bias + irreducible)
            ax.bar(x[fin], rest[fin], 0.62, color='#B3B3B3',                # the two terms of Eq. (bias_variance) that are not the variance, per voxel
                   label='squared bias + irreducible $\\frac{1}{|V|}(\\|\\mathbf{m}-\\hat{\\mathbf{m}}\\|^2+\\mathrm{tr}\\,\\mathbf{C})$')
            ax.bar(x[fin], var[fin], 0.62, bottom=rest[fin], color=BLUE, label='variance $\\frac{1}{|V|}\\mathrm{tr}\\,\\hat{\\mathbf{C}}$')
            if not fin.all():                                               # interim checkpoints: the same bars, hatched and light
                ax.bar(x[~fin], rest[~fin], 0.62, color='#E3E3E3', hatch='////', edgecolor='white', lw=0)
                ax.bar(x[~fin], var[~fin], 0.62, bottom=rest[~fin], color=LIGHTBLUE, hatch='////', edgecolor='white', lw=0)
            ax.axhline(SIGMA2 if SIGMA2 is not None else rest.min(), color=INK, lw=0.6, ls=(0, (3, 1.5)), label='bound on irreducible')
            ax.set_xticks(x); ax.set_xticklabels(labs); tilt(ax)
            ax.set_xlabel('rendering-loss weight $\\alpha$'); ax.set_ylabel('MSE per voxel ($10^{-3}$)'); panel(ax, j)
            narrow = bool(shown) and n3                                     # a narrow panel: the legend above the bars, not across the first one
            if narrow:
                from matplotlib.ticker import MultipleLocator
                ax.set_ylim(0, 1.32 * (rest + var).max()); ax.yaxis.set_major_locator(MultipleLocator(5))
            ax.legend(frameon=False, loc='upper right', borderpad=0, fontsize=5.4 if narrow else 5.8, handlelength=1.0, handletextpad=0.4)
    if grid is None:
        fig.tight_layout(w_pad=0.8 if n3 else 1.6)
        return save(fig, 'variability_tradeoff' + ('' if perception == PERCEPTION else f'_{perception}'))
    H = h_top + h_grid + gap                                                # the panels above, the image grid across the full width below
    for _ in range(3):                                                      # one pass leaves a band unused when the rectangle is not the whole figure
        fig.tight_layout(w_pad=0.8 if n3 else 1.6, rect=[0, (h_grid + gap) / H, 1, 1])
    axg = fig.add_axes([0, 0, 1, h_grid / H]); axg.imshow(gim, interpolation='none', aspect='auto'); axg.axis('off')   # 'none': the PDF keeps its pixels
    b0 = np.atleast_1d(axs)[0].get_position()                               # its letter: left as the letters above, at the height of its column headers
    fig.text(b0.x0 - 0.02 * b0.width, (h_grid * (1 - 0.005)) / H, f'({"abcdefgh"[len(VT_PANELS)]})', fontsize=7.5, weight='bold', ha='right', va='top')   # above the two-line 'Acquired' header
    save(fig, 'variability_combined' + ('' if perception == PERCEPTION else f'_{perception}'))


def render_weight_lpips():
    """Appendix: held-out PSNR against LPIPS (the main text shows PSNR against FID)."""
    d, sweep, extra = weights()
    fig, ax = plt.subplots(figsize=(2.6, 2.0))
    plane(ax, d, sweep, extra, 'lpips_holdout', 'LPIPS')
    ax.grid(color=LIGHT, lw=0.4); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc='lower right', handletextpad=0.2, borderpad=0, fontsize=6)
    save(fig, 'app_render_weight_lpips')


def sparsity():
    b = P.baseline_metrics(); b = b[b.C == 12]
    gen = generative()
    hos = ['stride2', 'stride3', 'stride4']; x = np.arange(3)
    fig, axs = plt.subplots(1, 4, figsize=(W, 1.7))
    for j, (ax, (k, name)) in enumerate(zip(axs, (('psnr', 'PSNR (dB)'), ('ssim', 'SSIM'), ('lpips', 'LPIPS'), ('fid', 'FID')))):
        ov = [P.ours_val(h, k) for h in hos]
        if gen is not None and (gen.method == 'ours').any():               # ours as in the comparison tables
            ov = [(float(gen[(gen.method == 'ours') & (gen.holdout == h)][f'{k}_holdout'].iloc[0]), v[1]) for h, v in zip(hos, ov)]
        ax.plot(x, [v[1] for v in ov], color=GREY, ls=(0, (3, 1.5)), lw=0.9, marker='o', ms=2.6, label='Linear interpolation')
        for m in MORDER:
            ax.plot(x, [float(b[(b.method == m) & (b.holdout == h)][f'{k}_holdout'].iloc[0]) for h in hos], color=P.MCOL[m], lw=0.9, marker='o',
                    ms=2.6, label=MLAB[m])
        for m, st in GEN.items():
            if gen is not None:
                ax.plot(x, [float(gen[(gen.method == m) & (gen.holdout == h)][f'{k}_holdout'].iloc[0]) for h in hos], color=st['color'], lw=1.1,
                        marker=st['marker'], ms=3.2, mec='white', mew=0.5, label=st['label'], zorder=4)
        ax.plot(x, [v[0] for v in ov], color=BLUE, lw=1.6, marker='o', ms=3.6, mec='white', mew=0.6, label='Ours', zorder=5)
        ax.set_xticks(x); ax.set_xticklabels(['2nd', '3rd', '4th']); ax.set_xlim(-0.25, 2.25)
        ax.set_xlabel('every $r$-th slice given'); ax.set_ylabel(f'{name}, withheld slices'); panel(ax, j)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.17), columnspacing=1.2, handlelength=1.6)
    fig.tight_layout(w_pad=0.6)
    save(fig, 'app_sparsity')


def slices_sweep():
    """Our model alone (one sample, no guidance, no fitting) for N = 2 ... 8 given slices (test set)."""
    s = json.load(open(RES / 'h2_test/slices_sweep.json'))
    ks = sorted(int(k) for k in s)
    fig, axs = plt.subplots(1, 3, figsize=(W, 1.75))
    for j, (ax, (mk, name)) in enumerate(zip(axs, (('psnr', 'PSNR (dB)'), ('ssim', 'SSIM'), ('lpips', 'LPIPS')))):
        for suf, lab, col, ls in (('', 'observed slices', LIGHTBLUE, '-'), ('_holdout', 'withheld slices', BLUE, '-'), ('_la', 'long-axis views', DARK, (0, (3, 1.5)))):
            m = np.array([s[str(n)]['ours'][mk + suf]['mean'] for n in ks])
            lo = np.array([s[str(n)]['ours'][mk + suf]['ci95'][0] for n in ks]); hi = np.array([s[str(n)]['ours'][mk + suf]['ci95'][1] for n in ks])
            ax.fill_between(ks, lo, hi, color=col, alpha=0.2, lw=0)
            ax.plot(ks, m, color=col, ls=ls, lw=1.4, marker='o', ms=3.4, mec='white', mew=0.6, label=lab)
        ax.set_xticks(ks); ax.set_xlabel('number of given slices'); ax.set_ylabel(name); panel(ax, j)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.1), columnspacing=1.5, handlelength=1.8)
    fig.tight_layout(w_pad=0.8)
    save(fig, 'app_slices_sweep')


def guidance_points():
    """n -> metrics of guidance with n gradient steps per sampling step (scale 2, t >= 0.8; 16 validation subjects)."""
    out = {}
    for f in ('inner_steps', 'inner_steps_more', 'inner_steps_extreme', 'inner_steps_max'):
        r = json.load(open(RES / f'guidance_sweep/{f}.json'))
        out[0] = r['baseline']
        for s, v in r['schedules'].items():
            if s.startswith('inner') and s.endswith('_late') and '2' in v:
                out[int(s[5:-5])] = v['2']
    return dict(sorted(out.items()))


def guidance_time():
    """Guidance with n gradient steps per sampling step against fitting after sampling: PSNR on the observed and the
    withheld slices against the time per subject, and the two against each other."""
    f = RES / 'guidance_sweep/timing.json'
    if not f.exists():
        return print('guidance_time: no timing yet')
    tm = json.load(open(f)); g = guidance_points(); c, _ = a6000(curves())
    ns = [n for n in g if n == 0 or n >= 50]
    tg = [tm['base_s'] + tm['per_gradient_step_s'] * 20 * n for n in ns]
    pm, ps = posthoc_of(c)
    t5 = json.load(open(RES / 'h2_test/timing.json'))['time_s']
    ph, tph = posthoc_time(c, pm, ps, t5)
    gp = c[(c.method == 'gauss_pou') & (c.step > 0)].sort_values('step')
    fig, axs = plt.subplots(1, 3, figsize=(W, 1.95))
    for j, (k, name) in enumerate((('psnr', 'PSNR (dB), observed slices'), ('psnr_holdout', 'PSNR (dB), withheld slices'))):
        ax = axs[j]
        ax.plot(gp.train_seconds, gp[k], color=P.MCOL['gauss_pou'], lw=0.9, label='Gaussian fitting (no prior)')
        ax.plot(tph, ph[k].to_numpy(), color=BLUE, lw=1.0, ls=(0, (3, 1.5)), label=f'Ours ({ps} steps) + Gaussian fitting')
        ax.plot(tg, [g[n][k] for n in ns], color=BLUE, lw=1.6, marker='o', ms=3.4, mec='white', mew=0.6, label='Ours + guidance ($n$ gradient steps)', zorder=4)
        for n, x in zip(ns, tg):
            if n in (0, 200, 2000, 10000):
                ax.annotate(f'{n}' if n < 1000 else f'{n // 1000}k', (x, g[n][k]), textcoords='offset points', xytext=(0, 4 if j == 0 else -8), ha='center', fontsize=6, color=BLUE)
        ax.set_xscale('log'); ax.minorticks_off(); ax.set_xlabel('time per subject (s)'); ax.set_ylabel(name); panel(ax, j)
    ax = axs[2]
    ax.plot(gp.psnr, gp.psnr_holdout, color=P.MCOL['gauss_pou'], lw=0.9)
    ax.plot(ph.psnr, ph.psnr_holdout, color=BLUE, lw=1.0, ls=(0, (3, 1.5)))
    ax.plot([g[n]['psnr'] for n in ns], [g[n]['psnr_holdout'] for n in ns], color=BLUE, lw=1.6, marker='o', ms=3.4, mec='white', mew=0.6, zorder=4)
    ax.set_xlim(24, 36.5); ax.set_ylim(14.5, 22)
    ax.set_xlabel('PSNR (dB), observed slices'); ax.set_ylabel('PSNR (dB), withheld slices'); panel(ax, 2, 'both')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.09), columnspacing=1.5, handlelength=1.8)
    fig.tight_layout(w_pad=0.8)
    save(fig, 'app_guidance_time')


TISSUE_NULL = None       # attention_tissue_null.py json: panel (b) of the attention figure with the self-attention left out and the
TISSUE_RUN = 'h2_ot'     # share that attention depending on distance only would give ("same tissue is local")


def attention():
    """Per layer, mean over subjects with a band of one standard deviation (paper_attention.py). With TISSUE_NULL, panel (b)
    shows the same-tissue share without the Gaussian's attention to itself, against uniform attention and against attention
    that depends on distance only (means over subjects)."""
    tn = json.load(open(TISSUE_NULL)) if TISSUE_NULL and Path(TISSUE_NULL).exists() else None
    tn = tn.get(TISSUE_RUN) if tn else None
    a = json.load(open(RES / 'representations/attention_subjects.json'))
    L = sorted(int(k) for k in a['layers'])
    arr = lambda k: np.array([a['layers'][str(l)][k] for l in L])             # (layers, subjects)
    fig, axs = plt.subplots(1, 3, figsize=(W, 1.6))
    for j, (ax, (key, ch, name)) in enumerate(zip(axs, (('dist', 'dist_uniform', 'attention distance between\nGaussians (mm)'),
                                                         ('same', 'same_chance', 'share of attention on\nthe same tissue class'),
                                                         ('near_slice', 'near_chance', 'share of slice attention on\nthe nearest given slice')))):
        if key == 'same' and tn:                                            # self left out; the distance-only baseline
            for k, col, ls, lw, lab, mk in (('uniform', GREY, (0, (3, 1.5)), 0.9, 'uniform attention', None),
                                            ('distance_matched', DARK, (0, (1, 1.2)), 1.1, 'distance only', None),
                                            ('actual', BLUE, '-', 1.6, 'model', 'o')):
                ax.plot(L, [tn[str(l)]['all'][k] for l in L], color=col, lw=lw, ls=ls, marker=mk, ms=3.4, mec='white', mew=0.6, label=lab)
            l4 = tn['8']['all']['distance_matched']                       # named under the line (the legend of (a) names the others)
            ax.annotate('distance only', (8, l4), textcoords='offset points', xytext=(0, -6), fontsize=5.8, color=DARK, ha='center', va='top')
            ax.set_xticks(L); ax.set_xlabel('layer'); ax.set_ylabel(name); panel(ax, j)
            continue
        for k, col, ls, lw, lab, mk in ((ch, GREY, (0, (3, 1.5)), 0.9, 'uniform attention', None), (key, BLUE, '-', 1.6, 'model', 'o')):
            v = arr(k); m, sd = v.mean(1), v.std(1)
            ax.fill_between(L, m - sd, m + sd, color=col, alpha=0.2, lw=0)
            ax.plot(L, m, color=col, lw=lw, ls=ls, marker=mk, ms=3.4, mec='white', mew=0.6, label=lab)
        ax.set_xticks(L); ax.set_xlabel('layer'); ax.set_ylabel(name); panel(ax, j)
    axs[0].legend(frameon=False, loc='upper right', bbox_to_anchor=(1.0, 0.87), borderpad=0)   # between the uniform level and the curve
    fig.tight_layout(w_pad=0.8)
    save(fig, 'app_attention')


TISSUE = np.array(['#C3C2B7', '#2A78D6', '#EB6834', '#1BAF7A'])                 # background, LV blood pool, LV myocardium, RV blood pool
TNAME = ['background', 'LV blood pool', 'LV myocardium', 'RV blood pool']


def attention_queries(name='h2', layers=(2, 6, 8, 10, 12), mass=0.5, letters='def', out='app_attention_queries'):
    """Where three query Gaussians look, one row per query (paper_attention_queries.py; one validation subject, t = 1,
    head mean, attention among the Gaussian tokens). (a) x-y view of all Gaussian centres in their tissue colour (faint)
    and, outlined, the Gaussians that together hold `mass` of the query's attention in that layer (marker area ~ weight;
    star: the query); below each map the median distance of these Gaussians from the query. (b) Share of the attention
    within a distance of the query, one curve per layer. (c) Share of the attention per tissue class, per layer.
    The three panels are labelled with `letters`: (d), (e), (f), as they continue attention() with (a) to (c)."""
    f = RES / f'representations/attention_queries_{name}.npz'
    if not f.exists():
        return print('attention_queries: no data yet (paper_attention_queries.py)')
    d = np.load(f)
    mus, lab, qs, L, A = d['mus_mm'], d['label'].astype(int), d['queries'], [int(l) for l in d['layers']], d['attn']
    HEAD, TXT, RED = '#000000', '#4D4D4D', '#E3141C'                            # VISUALIZATION.md: headers black, all other text dark grey
    nq, nl = len(qs), len(layers)
    m, gap, left, top, rowgap, gap_b, gap_c, right, bottom = 0.70, 0.05, 0.29, 0.17, 0.19, 0.44, 0.10, 0.03, 0.50   # inches
    cb = (W - left - nl * m - (nl - 1) * gap - gap_b - gap_c - right) / 2       # width of each of the two charts
    H = top + nq * m + (nq - 1) * rowgap + bottom
    cen = (mus[:, :2].min(0) + mus[:, :2].max(0)) / 2
    half = (mus[:, :2].max(0) - mus[:, :2].min(0)).max() / 2 * 1.03
    ramp = matplotlib.colors.LinearSegmentedColormap.from_list('layers', ['#B9D9F2', BLUE, '#001B33'])
    with plt.rc_context({'text.color': TXT, 'axes.labelcolor': TXT, 'xtick.labelcolor': TXT, 'ytick.labelcolor': TXT}):
        fig = plt.figure(figsize=(W, H))
        box = lambda x, r, w: fig.add_axes([x / W, (H - top - r * (m + rowgap) - m) / H, w / W, m / H])
        xb = left + nl * m + (nl - 1) * gap + gap_b
        for r, q in enumerate(qs):
            D = np.linalg.norm(mus - mus[q], axis=1)
            for j, l in enumerate(layers):
                w = A[r, L.index(l)]
                o = np.argsort(-w)
                sel = o[:int(np.searchsorted(np.cumsum(w[o]), mass)) + 1]
                ax = box(left + j * (m + gap), r, m)
                ax.scatter(mus[:, 0], mus[:, 1], c=TISSUE[lab], s=1.0, alpha=0.45, lw=0)
                ax.scatter(mus[sel, 0], mus[sel, 1], s=15 * w[sel] / w[sel].max() + 2.5, c=TISSUE[lab[sel]], edgecolors=INK, linewidths=0.3, zorder=3)
                ax.scatter(*mus[q, :2], marker='*', s=38, c=RED, edgecolors='white', linewidths=0.45, zorder=5)
                ax.set_xlim(cen[0] - half, cen[0] + half); ax.set_ylim(cen[1] - half, cen[1] + half)
                ax.set_xticks([]); ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(True); sp.set_color(GREY); sp.set_linewidth(0.4)
                ax.text(0.5, -0.05, f'median {np.median(D[sel]):.0f} mm', transform=ax.transAxes, ha='center', va='top', fontsize=6.5)
                if r == 0:
                    ax.text(0.5, 1.05, f'Layer {l}', transform=ax.transAxes, ha='center', va='bottom', fontsize=7, color=HEAD)
                if j == 0:
                    ax.text(-0.21, 0.5, f'query in\n{TNAME[lab[q]]}', transform=ax.transAxes, rotation=90, ha='center', va='center',
                            multialignment='center', linespacing=1.15)
                    if r == 0:
                        ax.text(-0.21, 1.05, f'({letters[0]})', transform=ax.transAxes, ha='center', va='bottom', fontsize=7.5, weight='bold', color=HEAD)
            ax = box(xb, r, cb)                                                 # (b) the attention within a distance of the query
            od = np.argsort(D)
            ds = np.linspace(0, 150, 301)
            for jl in range(len(L)):
                ax.plot(ds, np.cumsum(A[r, jl][od])[np.searchsorted(D[od], ds, side='right') - 1], color=ramp(jl / (len(L) - 1)), lw=0.8)
            ax.set_xlim(0, 150); ax.set_ylim(0, 1.0); ax.set_xticks([0, 50, 100, 150]); ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels(['0', '0.5', '1'])
            ax.grid(axis='y', color=LIGHT, lw=0.4); ax.set_axisbelow(True)
            if r == nq // 2:
                ax.set_ylabel('share of attention')
            if r == 0:
                ax.text(0, 1.05, f'({letters[1]})', transform=ax.transAxes, ha='left', va='bottom', fontsize=7.5, weight='bold', color=HEAD)
                ax.annotate('By distance', (0, 1.05), xycoords='axes fraction', xytext=(13, 0), textcoords='offset points', va='bottom', fontsize=7, color=HEAD)
                cax = ax.inset_axes([0.60, 0.10, 0.25, 0.075])                  # the layer ramp: 1 [light ... dark] 12
                cax.imshow(np.linspace(0, 1, 128)[None], cmap=ramp, aspect='auto', extent=(L[0], L[-1], 0, 1))
                cax.set_yticks([]); cax.set_xticks([])
                for sp in cax.spines.values():
                    sp.set_visible(False)
                for x_, y_, ha_, va_, s_ in ((-0.08, 0.5, 'right', 'center', f'{L[0]}'), (1.08, 0.5, 'left', 'center', f'{L[-1]}'), (0.5, 1.5, 'center', 'bottom', 'layer')):
                    cax.text(x_, y_, s_, transform=cax.transAxes, ha=ha_, va=va_, fontsize=6)
            ax.tick_params(labelbottom=r == nq - 1)
            if r == nq - 1:
                ax.set_xlabel('distance (mm)')
            ax = box(xb + cb + gap_c, r, cb)                                    # (c) the tissue the attention goes to
            base = np.zeros(len(L))
            for c in range(4):
                share = np.array([A[r, jl][lab == c].sum() for jl in range(len(L))])
                ax.bar(L, share, bottom=base, color=TISSUE[c], width=0.84, edgecolor='white', linewidth=0.25)
                base += share
            ax.set_xlim(L[0] - 0.6, L[-1] + 0.6); ax.set_ylim(0, 1.0); ax.set_xticks([l for l in L if l % 2 == 0]); ax.set_yticks([0, 0.5, 1])
            ax.tick_params(labelleft=False, labelbottom=r == nq - 1)
            if r == 0:
                ax.text(0, 1.05, f'({letters[2]})', transform=ax.transAxes, ha='left', va='bottom', fontsize=7.5, weight='bold', color=HEAD)
                ax.annotate('By tissue', (0, 1.05), xycoords='axes fraction', xytext=(13, 0), textcoords='offset points', va='bottom', fontsize=7, color=HEAD)
            if r == nq - 1:
                ax.set_xlabel('layer')
        from matplotlib.lines import Line2D
        hs = [Line2D([], [], ls='', marker='o', ms=4.2, mfc=TISSUE[c], mec='none', label=TNAME[c]) for c in range(4)]
        hs += [Line2D([], [], ls='', marker='*', ms=6.5, mfc=RED, mec='white', mew=0.4, label='query'),
               Line2D([], [], ls='', marker='o', ms=4.2, mfc='white', mec=INK, mew=0.5, label=f'holding {mass:.0%} of the attention')]
        fig.legend(handles=hs, loc='lower center', bbox_to_anchor=(0.5, 0.0), ncol=len(hs), frameon=False, columnspacing=1.3, handletextpad=0.2, borderpad=0, borderaxespad=0)
        save(fig, out)


def downstream_comparable():
    """Appendix: frozen subject features on the targets of the ViTa protocol that a model of the end-diastolic anatomy
    can be compared on (downstream_probes.py: ridge / logistic probes, 5-fold cross-validation, the same subjects and
    folds for every feature set). (a) R^2 of the regression targets, (b) AUC of the classification targets; one row per
    target, one dot per feature set. Left out: the seven targets that need end-systole, which our model does not see
    (LVESV, LVSV, LVEF, LVCO, RVESV, RVSV, RVEF), and the fine-tuned numbers of the ViTa paper (another protocol)."""
    f = RES / 'downstream_vita_protocol/probes.json'
    if not f.exists():
        return print('downstream_comparable: no results (downstream_probes.py)')
    d = json.load(open(f))
    # the last one is the model-free control: the mean and standard deviation of the 10 parameters over a subject's Gaussians,
    # i.e. what the denoiser is given, pooled like our features and without anything learned
    # ours twice: the mean Gaussian token and the mean register token (h2_register_features.py), both after layer 8
    models = [('h2 layer 8, t = 1', 'Ours, Gaussian tokens', BLUE), ('h2 registers layer 8, t = 1', 'Ours, registers', DARK),
              ('ViTa mean token', 'ViTa', '#A2AD00'), ('DINOv2 mean', 'DINOv2', '#E37222'),
              ('Gaussian stats (mean, std)', 'Gaussian parameters', GREY)]
    models = [m for m in models if m[0] in d['reg']['LVEDV']]
    reg = [('LVEDV', 'LVEDV'), ('LVM', 'LV mass'), ('RVEDV', 'RVEDV'), ('BMI', 'BMI'), ('weight', 'Weight'), ('height', 'Height'),
           ('age', 'Age'), ('SBP', 'Systolic BP'), ('pulse', 'Pulse')]
    cls = [('sex', 'Sex'), ('CAD', 'CAD'), ('infarct', 'Infarct'), ('hypertension', 'Hypertension'), ('diabetes', 'Diabetes')]
    HEAD, TXT = '#000000', '#4D4D4D'                                          # VISUALIZATION.md: headers black, all other text dark grey
    pitch, top, bottom = 0.2, 0.2, 0.56                                       # inches: one row of (a); margins (bottom: x label + legend)
    xl, wl, gap, wr = 0.74, 2.3, 0.92, 1.92                                   # left labels, left axes, labels of (b), right axes
    h = (len(reg) + 0.4) * pitch                                              # both panels: the same height
    H = top + h + bottom
    with plt.rc_context({'text.color': TXT, 'axes.labelcolor': TXT, 'xtick.labelcolor': TXT, 'ytick.labelcolor': TXT}):
        fig = plt.figure(figsize=(W, H))

        def rows(i, x0, w, lab_w, items, get, lo, hi, xlabel):
            ax = fig.add_axes([x0 / W, (H - top - h) / H, w / W, h / H])
            off = 0.09 * (len(items) + 0.4) / (len(reg) + 0.4)                # the dots' vertical offset: the same in inches in both panels
            for r, (k, lab) in enumerate(items):
                y = len(items) - 1 - r
                vals = [get(k, m) for m, *_ in models]
                ax.plot([min(vals), max(vals)], [y, y], color=LIGHT, lw=1.6, zorder=1, solid_capstyle='round')
                for (m, name, col), v, dy in zip(models, vals, off * (np.arange(len(models))[::-1] - (len(models) - 1) / 2)):
                    ax.plot([v], [y + dy], ls='', marker='o', ms=4.2, color=col, mec='white', mew=0.6, zorder=3, clip_on=False,
                            label=name if r == 0 else None)
            ax.set_yticks(range(len(items))); ax.set_yticklabels([lab for _, lab in items][::-1], fontsize=7)
            ax.set_ylim(-0.7, len(items) - 0.3); ax.set_xlim(lo, hi); ax.set_xlabel(xlabel)
            ax.grid(axis='x', color=LIGHT, lw=0.4); ax.set_axisbelow(True); ax.tick_params(axis='y', length=0)
            ax.spines['left'].set_visible(False)
            ax.text(-lab_w / w, 1.0, f'({"ab"[i]})', transform=ax.transAxes, fontsize=7.5, weight='bold', ha='left', va='bottom', color=HEAD)
            return ax

        a0 = rows(0, xl, wl, xl - 0.02, reg, lambda k, m: d['reg'][k][m]['r2'], 0.0, 1.0, '$R^2$, regression targets')
        rows(1, xl + wl + gap, wr, gap - 0.2, cls, lambda k, m: d['cls'][k][m]['auc'], 0.5, 1.0, 'AUC, classification targets')
        h_, l_ = a0.get_legend_handles_labels()                              # one legend below both panels
        fig.legend(h_, l_, loc='lower center', bbox_to_anchor=(0.5, 0.0), ncol=len(h_), frameon=False, borderpad=0, borderaxespad=0,
                   handletextpad=0.3, columnspacing=1.3)
        save(fig, 'app_downstream')


def rope_channels():
    """What the rotated and the unrotated attention channels do (rope_channels.py; attention among the Gaussian tokens
    at t = 1; mean over subjects, band: one standard deviation). (a) the spread of the two parts of the logits over the
    keys; (b) the attention distance and (c) the share on the query's own tissue class of the attention computed from
    all channels, from the rotated ones alone and from the unrotated ones alone, with their values under uniform
    attention."""
    f = RES / 'representations/rope_channels.json'
    if not f.exists():
        return print('rope_channels: no results (rope_channels.py)')
    a = json.load(open(f))
    L = sorted(int(k) for k in a['layers'])
    arr = lambda k: np.array([a['layers'][str(l)][k] for l in L])             # (layers, subjects)
    nr, nh = a['rope_dims'], a['head_dim']
    FULL, ROT, PLAIN = f'all {nh} channels', f'the {nr} rotated channels only', f'the {nh - nr} unrotated channels only'
    st = {FULL: dict(color=BLUE, lw=1.8, marker='o', ms=3.4, mec='white', mew=0.6, zorder=3),
          ROT: dict(color=DARK, lw=0.9, ls=(0, (3, 1.5)), zorder=4),
          PLAIN: dict(color=LIGHTBLUE, lw=1.4, marker='o', ms=3.0, mec='white', mew=0.5, zorder=2),
          'uniform attention': dict(color=GREY, lw=0.9, ls=(0, (1, 1.5)), zorder=1)}
    fig, axs = plt.subplots(1, 3, figsize=(W, 1.7))

    def line(ax, key, name):
        v = arr(key); m, sd = v.mean(1), v.std(1)
        ax.fill_between(L, m - sd, m + sd, color=st[name]['color'], alpha=0.18, lw=0)
        ax.plot(L, m, label=name, **st[name])

    ax = axs[0]                                                               # how much each part can shape the attention
    line(ax, 'std_rot', ROT); line(ax, 'std_plain', PLAIN)
    ax.lines[0].set(lw=1.6, ls='-', marker='o', ms=3.2, mec='white', mew=0.6)   # here the rotated part is a series of its own
    ax.set_ylim(0, None); ax.set_ylabel('spread of the logits\nover the keys'); ax.set_xlabel('layer'); ax.set_xticks(L[1::2]); panel(ax, 0)
    for j, (pre, uni, name) in enumerate((('dist', 'dist_uniform', 'attention distance between\nGaussians (mm)'),
                                          ('same', 'same_chance', 'share of attention on\nthe same tissue class'))):
        ax = axs[j + 1]
        line(ax, uni, 'uniform attention'); line(ax, f'{pre}_plain', PLAIN); line(ax, f'{pre}_full', FULL); line(ax, f'{pre}_rot', ROT)
        ax.set_ylabel(name); ax.set_xlabel('layer'); ax.set_xticks(L[1::2]); panel(ax, j + 1)
    axs[1].set_ylim(0, None)
    h, l = axs[1].get_legend_handles_labels()
    o = [l.index(n) for n in (FULL, ROT, PLAIN, 'uniform attention')]
    fig.legend([h[i] for i in o], [l[i] for i in o], loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.11), columnspacing=1.3, handlelength=1.9)
    fig.tight_layout(w_pad=0.8)
    save(fig, 'app_rope_channels')


if __name__ == '__main__':
    style()
    collect_timing()
    for f in (time_quality, posthoc_fit, variability_tradeoff, render_weight_lpips, sparsity, slices_sweep, guidance_time, attention, attention_queries, downstream_comparable, rope_channels):
        f()
