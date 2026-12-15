"""Final results of the paper (2026-12-09): the final model h2_ot (Hungarian noise pairing, rendering-loss weight 150,
step 436k) and every baseline on the 100 TEST subjects. Collects the evaluations of runs/final_eval into
assets/results/final, writes the paper's tables as LaTeX and draws the charts with the functions of paper_charts.py.

    python scripts/analysis/final_results.py collect      # runs/final_eval -> assets/results/final
    python scripts/analysis/final_results.py tables       # -> assets/results/final/tables/*.tex
    python scripts/analysis/final_results.py charts       # -> assets/visuals/final/*.pdf|png
    python scripts/analysis/final_results.py status       # which evaluations are finished

Where the numbers come from (all: test split, 100 subjects, end-diastolic frame):
  ours                 runs/final_eval/ours/test_<protocol>_s<steps>      scripts/eval/heldout_world.py (one sample, no guidance)
  linear interpolation the *_holdout_linear columns of the same evaluation
  SIREN, Gaussian fit  <compression_results>/single_subject/...           the test runs of the compression study (read only)
  meta-learned, grid   runs/final_eval/baselines/<method>/compr_12        runs/final_eval/baseline_ft.sbatch (settings of the validation runs)
  DMCVR, CaLID         runs/final_eval/{dmcvr,calid}/test_ho-<protocol>   10 sampling steps, runs/final_eval/wave1.sh
Main table and sparsity table: ours with 10 sampling steps (as DMCVR and CaLID). Ablation, weight sweep, slice-count
sweep: 50 steps.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_charts as C  # noqa: E402
import presentation_charts as P  # noqa: E402
from paper_tables import marks, num  # noqa: E402

FINAL = Path('runs/final_eval')
RES = Path('assets/results/final')
OUT = Path('assets/visuals/final')
TAB = RES / 'tables'
RUN = 'h2_ot'
HOS = ['stride2', 'stride3', 'stride4']
HNAME = {'stride2': 'every 2nd', 'stride3': 'every 3rd', 'stride4': 'every 4th'}
ORDER = ['linear', 'siren', 'gauss_pou', 'metalearn', 'feat_grid_cohort', 'dmcvr', 'calid', 'inr_prior', 'ours']
# inr_prior ("HyperDiff"): the HyperDiffusion-style baseline -- our generative model trained on SIREN weights. HYPERDIFF is the run
# under compression_results used in the paper: gen_inr/compr_12/100_B_init_rls50 (100 training subjects,
# rendering-loss weight 50, best checkpoint at 20k steps, 50 sampling steps). Before: gen_inr_naive/compr_12/10k_B_photo_rls50 (highest
# validation PSNR) and gen_inr/compr_12/1k_B_init_rls5 (best LPIPS); their scored samples stay in
# runs/final_eval/hyperdiffusion/<run>. Prior only: the samples of the test split, every other slice given, scored without any
# fitting step (scripts/eval/inr_prior_samples_eval.py), which adds the FID the baseline's own evaluation lacks.
HYPERDIFF_NOTE = {   # what the comment under Table 1 says about the run
    'gen_inr_naive/compr_12/10k_B_photo_rls50': '10,000 training subjects, rendering-loss weight 50, best-validation checkpoint (step 50k)',
    'gen_inr/compr_12/1k_B_init_rls5': '1,000 training subjects, rendering-loss weight 5, best-validation checkpoint (step 180k)',
    'gen_inr/compr_12/100_B_init_rls50': '100 training subjects (the other learned baselines: 10,000), rendering-loss weight 50, last checkpoint (step 242k)',
    'gen_inr/compr_12/100_B_init_rls50_eulerSteps25': '100 training subjects (the other learned baselines: 10,000), rendering-loss weight 50, last checkpoint (step 242k)',
    'gen_inr/compr_12/1k_B_init_rls5_eulerSteps25': '1,000 training subjects, rendering-loss weight 5, last checkpoint (step 244k)'}
HYPERDIFF_STEPS = {'gen_inr/compr_12/100_B_init_rls50_eulerSteps25': 25, 'gen_inr/compr_12/1k_B_init_rls5_eulerSteps25': 25}   # default 50
HYPERDIFF = 'gen_inr/compr_12/100_B_init_rls50_eulerSteps25'   # the chosen run (100_B_init_rls50, last checkpoint, step
    # 242k) sampled with 25 Euler steps, the step count of its in-training validation (50 steps perform much worse). The baseline's
    # infer_last samples, snapshot in runs/final_eval/hyperdiffusion/snapshots/. Before: the same run at 50 steps (12.97 dB / LPIPS 0.288),
    # before that gen_inr_naive/10k_B_photo_rls50
CITE = {'linear': 'Linear interpolation', 'siren': r'SIREN~\cite{sitzmann2020siren}', 'gauss_pou': r'Gaussian fitting~\cite{dannecker2026svr}',
        'metalearn': r'Meta-learned init.~\cite{nichol2018reptile}', 'feat_grid_cohort': 'Cohort feature grid', 'dmcvr': r'DMCVR~\cite{dmcvr}',
        'calid': r'CaLID~\cite{calid}', 'inr_prior': r'HyperDiff~\cite{erkoc2023hyperdiffusion}', 'ours': r'\textbf{Ours}'}
PLAIN = {'linear': 'Linear interpolation', 'siren': 'SIREN', 'gauss_pou': 'Gaussian fitting', 'metalearn': 'Meta-learned init.',
         'feat_grid_cohort': 'Cohort feature grid', 'dmcvr': 'DMCVR', 'calid': 'CaLID', 'inr_prior': 'HyperDiff', 'ours': r'\textbf{Ours}'}
HELD = ['psnr_holdout', 'ssim_holdout', 'lpips_holdout', 'fid_holdout']
LA = ['psnr_la_2ch', 'psnr_la_3ch', 'psnr_la_4ch', 'psnr_la', 'ssim_la', 'lpips_la', 'fid_la']
# The rendering-loss weight sweep (Hungarian pairing) at a common training length (runs/final_eval/wave3.sh b): every sweep
# run at its 131,072-step snapshot, the final model at its 130,000-step snapshot; the runs with weight 250 and 500 are
# still training and enter with an interim checkpoint (label with *). (name in the evaluation, label, position)
PD_RUNS = [('h2ot_rs0_step_0131072', '0', 0), ('h2ot_rs5_step_0131072', '5', 1), ('h2ot_rs12p5_step_0131072', '12.5', 2),
           ('h2ot_rs25_step_0131072', '25', 3), ('h2ot_rs50_step_0131072', '50', 4), ('h2_rs75_step_0131072', '75', 5),
           ('h2_ot_step_0130000', '150', 6), ('h2ot_rs250', '250', 7), ('h2ot_rs500', '500', 8)]
# 250 / 500: the checkpoints at 110,000 / 112,000 steps of their continuations towards 131,072 (runs/final_eval/c131k_interim),
# used as the measurements of the figure since 2026-12-11 evening; no '*' any more
# the same sweep with every run at its last checkpoint (unequal training lengths; 150 = the final model as in the tables)
PD_LATEST = [('h2ot_rs0', '0'), ('h2ot_rs5', '5'), ('h2ot_rs12p5', '12.5'), ('h2ot_rs25', '25'), ('h2ot_rs50', '50'), ('h2_rs75', '75'),
             (RUN, '150'), ('h2_rs150', '150sweep'), ('h2_final', '150indep')]
# the ablation ladder: (row, change, run folder under runs/lrz_ckpt)
LADDER = [('a', 'DINOv2 image tokens', 'a'), ('b', '+ acquisition geometry', 'b'), ('c', r'DINOv2 $\rightarrow$ patch embedding', 'c'),
          ('d', '+ 3D RoPE', 'd'), ('e', '+ photometric terms', 'h2_final'), ('f', '+ Hungarian matching', RUN)]


def hyperdiff_time_point():
    """HyperDiff in the time figure. Once runs/final_eval/hyperdiffusion/steps_sweep is FINISHED: a curve over 1 ... 100
    Euler steps (our runs of its infer.py on the A6000, run.sh there). Until then: one point from the baseline's own inference of HYPERDIFF (25 Euler steps with photometric guidance), mean metrics
    over the 100 test subjects and the MEDIAN sampling time per subject (its infer.py: sample_weights between two cuda
    synchronisations; measured on an NVIDIA A40, the GA102 chip of our RTX A6000), every other slice given (every2) and
    all slices given (none). Read from the snapshot of 2026-12-11 night (his folders change)."""
    import csv, statistics
    snap = FINAL / 'hyperdiffusion/snapshots' / Path(HYPERDIFF).name / 'time_figure'
    out = dict(label='HyperDiff', color='#7A5195', marker='D')
    for proto in ('every2', 'none'):
        d = snap / f'test_ho-{proto}'
        sm = json.load(open(d / 'summary.json'))
        t = statistics.median(float(r['train_seconds']) for r in csv.DictReader(open(d / 'metrics_subjects.csv')))
        out[proto] = dict(t=t, **{k: sm[k] for k in ('psnr', 'lpips', 'psnr_holdout', 'lpips_holdout') if k in sm})
    sweep = FINAL / 'hyperdiffusion/steps_sweep'                            # our own runs of its inference over the number of steps
    if (sweep / 'FINISHED').exists():
        for proto in ('every2', 'none'):
            st = {}
            for d in sorted(sweep.glob(f'{proto}_s*')):
                n = d.name.rsplit('_s', 1)[1]
                tdir = sweep / f'timing_none_s{n}' if proto == 'none' else d     # all slices: timed on the A6000 afterwards
                f, tf = d / 'prior/summary.json', tdir / 'prior/metrics_subjects.csv'
                if not (f.exists() and tf.exists()):
                    continue
                sm = json.load(open(f))
                t = statistics.median(float(r['train_seconds']) for r in csv.DictReader(open(tf)))
                st[n] = dict(t=t, **{k: sm[k] for k in ('psnr', 'lpips', 'psnr_holdout', 'lpips_holdout') if k in sm})
            if st:
                out[proto] = dict(steps=st)
    return out


def configure():
    """Point the chart modules at the test split and the final model."""
    for M in (C, P):
        M.RES, M.MAINSET, M.BASESET, M.SPLIT = RES, 'h2_test', 'baselines_test', 'test'
    P.EVAL, P.RUN, P.LEARNED_ROOT, P.PD_RUNS = FINAL, RUN, FINAL / 'baselines', PD_RUNS
    C.OUT, C.POSTHOC_ROOT = OUT, FINAL
    # Fig. 4: LPIPS on the perception axis; no weight singled out as ours (every model of the sweep is ours);
    # the schematic true trade-off with its regions; sigma^2 = the smallest remainder of ANY evaluated model (also the last
    # checkpoints), so that nothing we measured lies in the region marked impossible
    C.OURS_WEIGHT, C.PERCEPTION, C.PD_SCHEMATIC = None, 'lpips', True
    rs = [x['rest'] for f in ('variance_decomposition.json', 'variance_decomposition_latest.json') if (RES / 'render_weight' / f).exists()
          for x in json.load(open(RES / 'render_weight' / f)).values()]
    C.SIGMA2 = min(rs) * 1e3 if rs else None
    # every other evaluated method in the plane of Fig. 4 (a): (mean LPIPS, mean squared error per voxel x 1e-3) on the withheld slices of
    # the 100 test subjects, from the per-subject logs (squared error = 10^(-PSNR/10) per subject). The schematic must respect them.
    def _pt(d):
        r = [pd.read_csv(f).iloc[-1] for f in sorted(Path(d).glob('*/log_eval.csv'))]
        t = pd.DataFrame(r)
        return (float(t.lpips_holdout.mean()), float((10 ** (-t.psnr_holdout / 10)).mean() * 1e3)) if len(t) >= 100 else None
    oth = [_pt(FINAL / f'steps_sweep/{m}/s{n}') for m in ('calid', 'dmcvr') for n in (2, 3, 5, 10, 25, 50, 100)]
    oth += [_pt(FINAL / 'ours/test_stride2_s10' / RUN), _pt(FINAL / 'ours/test_stride2_s50' / RUN), _pt(FINAL / 'ablation/test_h2_final/h2_final')]
    oth += [_pt(d) for k, d in method_dirs('stride2').items() if k not in ('ours', 'dmcvr', 'calid')]
    C.PD_OTHERS = [q for q in oth if q is not None] if C.PERCEPTION == 'lpips' else []
    # Fig. 4 (a), 2026-12-10: no assumed curve (PD_STYLE 'hint'), zoomed out with the other methods as points --
    # without DMCVR and CaLID, which he considers unfair to compare against here
    # the observed panels of the time and the guidance figures with ALL slices given (collect_allslices)
    C.OBS_ALL = dict(curves=RES / 'allslices/curves.csv', steps=FINAL / 'allslices/ours_steps.json', timing=FINAL / 'allslices/timing_ours.json',
                     guided=RES / 'guidance_sweep/fitter_eval_splat_all.json', prior_only=RES / 'guidance_sweep/fitter_eval_prior_only_all.json')
    C.TISSUE_NULL, C.TISSUE_RUN = FINAL / 'pairing/attention_tissue_null.json', RUN   # attention figure (b): the distance-only baseline
    C.POSTHOC_TWO = True                                                     # post-hoc figure: (a) observed, (b) withheld, PSNR and LPIPS each
    C.PD_STYLE = 'hint'
    C.VT_PANELS = ('plane', 'bars')                                          # no separate variance panel: it is the blue part of the bars
    # the 'best perception' line (2026-12-10): the lowest LPIPS of our models on the slices they are GIVEN -- a model
    # cannot be expected to render a withheld slice better than a given one; every withheld-slice result lies right of it
    try:
        dw, sw, _ = C.weights(); C.PD_BEST_P = float(min(dw[r]['lpips'] for r, _ in sw))
    except (FileNotFoundError, KeyError):
        C.PD_BEST_P = None
    md = method_dirs('stride2')
    lin = [pd.read_csv(f).iloc[-1] for f in sorted(Path(md['ours']).glob('*/log_eval.csv'))]
    lin = pd.DataFrame(lin)
    spec = [('Linear interpolation', (float(lin.lpips_holdout_linear.mean()), float((10 ** (-lin.psnr_holdout_linear / 10)).mean() * 1e3)), C.GREY, 'o', (-3, 11.5), 'left', dict(leader=True, relpos=(0.04, 0.0))),
            ('SIREN', _pt(md['siren']), P.MCOL['siren'], 'D', (3, 6.5), 'center', {}),
            ('Gaussian fitting', _pt(md['gauss_pou']), P.MCOL['gauss_pou'], 'D', (5, 0), 'left', {}),
            ('Meta-learned init.', _pt(md['metalearn']), P.MCOL['metalearn'], 'D', (4, -7), 'left', {}),
            ('Cohort\nfeature grid', _pt(md['feat_grid_cohort']), P.MCOL['feat_grid_cohort'], 'D', (5, 0), 'left', {}),
            ('HyperDiff', _pt(md['inr_prior']), '#7A5195', 'D', (-5, 0), 'right', {})]   # the final model (436k) is not drawn: only the sweep
    C.TQ_POINTS = [hyperdiff_time_point()]                                  # time figure: HyperDiff as one point per panel
    C.PD_YCAP = 31.0                                                         # HyperDiff (100_B_init_rls50, last checkpoint) lies at ~50+: off the top
    C.PD_SHOWN = [dict(name=n, x=q[0], y=q[1], color=c, marker=m, off=o, ha=h, **kw) for n, q, c, m, o, h, kw in spec if q is not None]
    C.TIMING = FINAL / 'timing_a6000'
    C.GUIDED = {'splat': FINAL / 'posthoc_guided_splat'}
    C.PRIOR_ONLY = FINAL / 'posthoc_uncond'


def summary(f):
    """cohort_summary.csv -> {metric: mean}."""
    t = pd.read_csv(f)
    return {r.metric: float(r['mean']) for _, r in t.iterrows()}, int(t.n.max())


def method_dirs(ho):
    B = P.BASELINE_ROOT
    last = lambda m: next(iter(sorted((FINAL / 'baselines' / m / 'compr_12').glob(f'test_ho-{ho}_s*'))[-1:]), Path('/nonexistent'))
    return dict(siren=B / f'single_subject/siren/compr_12/test_c12_ho-{ho}', gauss_pou=B / f'single_subject/gauss_pou/compr_12/test_ho-{ho}',
                metalearn=last('metalearn'), feat_grid_cohort=last('feat_grid_cohort'), dmcvr=FINAL / f'dmcvr/test_ho-{ho}',
                calid=FINAL / f'calid/test_ho-{ho}', ours=FINAL / f'ours/test_{ho}_s10' / RUN,
                # every 2nd slice: the baseline's samples (named every2 there = stride2); every 3rd / 4th: our runs of its inference (infer25/run.sh)
                inr_prior=FINAL / f"hyperdiffusion/{HYPERDIFF.rsplit('/', 1)[1]}/compr_12/test_ho-{'every2' if ho == 'stride2' else ho}_infer")


def collect_methods():
    """All methods per protocol -> generative_baselines/metrics_10steps.csv (the name the chart functions read)."""
    rows = []
    for ho in HOS:
        for m, d in method_dirs(ho).items():
            f = d / 'cohort_summary.csv'
            if not f.exists():
                print(f'  missing: {m} {ho} ({f})'); continue
            s, n = summary(f)
            if n < 100:
                print(f'  unfinished: {m} {ho} ({n} of 100 subjects), left out'); continue
            rows.append(dict(method=m, holdout=ho, n=n, train_seconds=s.get('train_seconds'), **{k: s[k] for k in HELD + LA if k in s}))
            if m == 'ours':
                rows.append(dict(method='linear', holdout=ho, n=n, **{k: s[k + '_linear'] for k in HELD}))
    d = pd.DataFrame(rows)
    d['order'] = d.method.map(ORDER.index)
    d = d.sort_values(['holdout', 'order']).drop(columns='order')
    o = RES / 'generative_baselines'; o.mkdir(parents=True, exist_ok=True)
    d.round(4).to_csv(o / 'metrics_10steps.csv', index=False)
    print('wrote', o / 'metrics_10steps.csv', len(d), 'rows;', {h: int((d.holdout == h).sum()) for h in HOS})
    return d


def collect_ours():
    """The 50-step evaluations of the final model in the layout of presentation_charts.collect_split (heldout_<protocol>.json
    with bootstrap intervals, slices_sweep.json), the steps sweep and the target fit."""
    for d in sorted((FINAL / 'ours').glob('test_*_s50')):
        if not (d / 'summary.json').exists():
            continue
        link = FINAL / d.name[:-4]
        if not link.exists():
            link.symlink_to(Path('ours') / d.name)
    P.collect_split('test')
    f = FINAL / 'ours/steps_sweep.json'
    if f.exists():
        shutil.copy(f, RES / 'h2_test/steps_sweep.json')


def sweep_row(f, run, label):
    s_ = json.load(open(f))
    r = {k.split('/', 1)[1]: v for k, v in s_.items() if k.startswith(run + '/')}
    r['linear_fid_holdout'] = s_.get('linear/fid_holdout'); r['label'] = label
    r['step'] = int(pd.read_csv(sorted(f.parent.glob(f'{run}/*/log_eval.csv'))[0]).step.iloc[-1])
    return r


def collect_weights():
    """The weight sweep: the two-axis evaluation per run -> render_weight/render_weight.json (as
    presentation_charts.collect_render_weight) and the variance decomposition, at the common training length (the figure);
    the same with every run at its last checkpoint -> *_latest.json (Figure 1 (c), the second block of the numbers table)."""
    (RES / 'render_weight').mkdir(parents=True, exist_ok=True)
    out = {}
    for run, label, _ in PD_RUNS:
        f = FINAL / f"pd_matched/test_{label.rstrip('*')}/summary.json"
        if not f.exists():
            print('  missing:', f); continue
        out[run] = sweep_row(f, run, label)
    json.dump(out, open(RES / 'render_weight/render_weight.json', 'w'), indent=1)
    late = {}
    for run, label in PD_LATEST:
        f = {RUN: FINAL / 'ours/test_stride2_s50', 'h2_final': FINAL / 'ablation/test_h2_final'}.get(run, FINAL / f'pd/test_{run}') / 'summary.json'
        if not f.exists():
            print('  missing:', f); continue
        late[run] = sweep_row(f, run, label)
    json.dump(late, open(RES / 'render_weight/render_weight_latest.json', 'w'), indent=1)
    vd = {}                                                                 # one file per model (the task queue), keyed by the label
    for f in sorted((FINAL / 'pd_matched').glob('var_*.json')):
        vd.update(json.load(open(f)))
    json.dump({l: vd[l] for _, l, _ in PD_RUNS if l in vd}, open(RES / 'render_weight/variance_decomposition.json', 'w'), indent=1)
    vl = {}
    for f in sorted((FINAL / 'pd').glob('var_*.json')):
        vl.update(json.load(open(f)))
    json.dump({l: vl[l] for _, l in PD_LATEST if l in vl}, open(RES / 'render_weight/variance_decomposition_latest.json', 'w'), indent=1)
    print('wrote', RES / 'render_weight/render_weight.json', [r['label'] for r in out.values()], '| latest', [r['label'] for r in late.values()])


def collect_ablation():
    rows = []
    for row, change, run in LADDER:
        f = (FINAL / 'ours/test_stride2_s50' if run == RUN else FINAL / f'ablation/test_{run}') / 'summary.json'
        if not f.exists():
            print('  missing:', f); continue
        s = json.load(open(f))
        r = {k.split('/', 1)[1]: v for k, v in s.items() if k.startswith(run + '/')}
        step = int(pd.read_csv(sorted(f.parent.glob(f'{run}/*/log_eval.csv'))[0]).step.iloc[-1])
        rows.append(dict(id=row, adds=change, run=run, step=step, **{k: r[k] for k in ('psnr', 'lpips', 'fid_recon', 'psnr_holdout', 'lpips_holdout',
                                                                                     'ssim_holdout', 'fid_holdout', 'psnr_la', 'lpips_la', 'fid_la') if k in r}))
    alt = FINAL / 'ablation/test_h2/summary.json'                           # the earlier row (e): independent pairing with weight 50
    extra = None
    if alt.exists():
        s = json.load(open(alt)); extra = dict(run='h2', note='independent pairing, rendering-loss weight 50 (the earlier row e)',
                                               **{k.split('/', 1)[1]: v for k, v in s.items() if k.startswith('h2/')})
    json.dump(dict(note='Ablation ladder on the test split (heldout_world: 100 subjects, every other SAX slice withheld, one sample, 50 steps, no '
                        'guidance), each run at its last checkpoint. Row e = h2_final: the configuration of the final model with independent '
                        'noise pairing (rendering-loss weight 150 from step 172k on, 50 before).', ladder=rows, earlier_row_e=extra),
              open(RES / 'ablation_ladder.json', 'w'), indent=1)
    print('wrote', RES / 'ablation_ladder.json', [r['id'] for r in rows])


def collect_gen_steps():
    """Quality and time against the number of sampling steps of DMCVR and CaLID (runs/final_eval/steps_sweep: sampled one
    after the other, alone on the RTX A6000, so the seconds they record are the times of the figure; 100 test subjects)
    and our 0-step point (the noise itself) -> generative_baselines/steps_sweep.json and h2_test/steps_sweep.json."""
    W = FINAL / 'steps_sweep'
    out = {}
    for m in ('dmcvr', 'calid'):
        out[m] = {}
        # step 0 = <method>/noise: the noise the sampler starts from, read out as an image (not s0, the methods' own 0-step output)
        dirs = [(0, W / m / 'noise')] + [(int(q.name[1:]), q) for q in sorted((W / m).glob('s*'), key=lambda q: int(q.name[1:])) if q.name != 's0']
        for n_, d in dirs:
            rows = [pd.read_csv(f).iloc[-1] for f in sorted(d.glob('*/log_eval.csv'))]
            if len(rows) < 100:
                print(f'  unfinished: {m} {d.name} ({len(rows)} of 100 subjects), left out'); continue
            t = pd.DataFrame(rows)
            out[m][str(n_)] = dict(n=len(t), seconds=float(t.train_seconds.median()),
                                      **{k: float(t[k].mean()) for k in ('psnr_holdout', 'ssim_holdout', 'lpips_holdout')})
    (RES / 'generative_baselines').mkdir(parents=True, exist_ok=True)
    json.dump(dict(note='Test split, 100 subjects, every other slice given. steps: DDIM steps of the inversion of the given slices and of the '
                        'sampling (the same number for both, as in the methods). 0 steps: the noise the sampler starts from, read out as an image '
                        '(DMCVR: standard Gaussian noise in image space, channel mean; CaLID: standard Gaussian latents through its VAE decoder). '
                        'seconds: median over subjects for the withheld slices, RTX A6000 with nothing else on it.', **out),
              open(RES / 'generative_baselines/steps_sweep.json', 'w'), indent=1)
    f, g = W / 'ours_s0.json', RES / 'h2_test/steps_sweep.json'
    if f.exists() and g.exists():
        a = json.load(open(g)); a['steps'].update(json.load(open(f))['steps'])
        a['steps'] = {k: a['steps'][k] for k in sorted(a['steps'], key=int)}
        json.dump(a, open(g, 'w'), indent=1)
    print('generative steps sweep', {m: sorted(int(k) for k in v) for m, v in out.items()})


def collect_times():
    """The timing run on the idle RTX A6000 (runs/final_eval/timing.sh) -> h2_test/timing.json (our sampler against the
    number of steps) and timing_a6000/steps10_summary.json (ours, linear interpolation, DMCVR, CaLID with 10 steps), the
    two files paper_charts.collect_timing and the charts read."""
    T = FINAL / 'timing_a6000'
    f = T / 'ours.json'
    if not f.exists():
        return print('  no timing run yet (runs/final_eval/timing.sh)')
    o = json.load(open(f))
    (RES / 'h2_test').mkdir(parents=True, exist_ok=True)
    json.dump(dict(gpu=o['gpu'], subjects=o['subjects'], note=o['note'], model=o['model'], split=o['split'], time_s=o['time_s']),
              open(RES / 'h2_test/timing.json', 'w'), indent=1)
    s10 = dict(ours=o['time_s']['10'], linear=o['linear_s'], n_ours=o['subjects'])
    q = sorted((T / 'steps10/dmcvr_stride2').glob('*/log_eval.csv'))
    if q:
        s10.update(dmcvr=float(np.median([pd.read_csv(x).train_seconds.iloc[-1] for x in q])), n_dmcvr=len(q))
    q = sorted((T / 'steps10/calid_stride2/dense').glob('*.npz'))
    if q:
        s10.update(calid=float(np.median([np.load(x)['seconds'][0] for x in q])), calid_rounds=1, n_calid=len(q))
    json.dump(dict(stride2=s10), open(T / 'steps10_summary.json', 'w'), indent=1)
    print('timing', {k: round(v, 4) for k, v in s10.items()})


ALL = FINAL / 'allslices'                   # the run with all short-axis slices given (runs/final_eval/allslices/queue.txt)


def collect_allslices():
    """All slices given (protocol none), TEST split, 100 subjects -> allslices/curves.csv in the format of baselines_curves.csv
    (holdout 'none'): Gaussian fitting and SIREN (compression study), meta-learned init. and the cohort feature grid
    (runs/final_eval/allslices/baselines), the post-hoc fit from our 5-step sample; the guided and the prior-only samples ->
    guidance_sweep/fitter_eval_{splat,prior_only}_all.json. Cohorts with fewer than 100 finished subjects are left out."""
    import argparse as _ap
    from cardiac_eval import cohort as _cohort
    o = RES / 'allslices'; o.mkdir(parents=True, exist_ok=True)
    curves = []

    def add(method, d):
        ms, cs = d / 'metrics.csv', d / 'cohort_summary.csv'
        n_done = len(list(d.glob('*/DONE')))
        if method == 'h2_posthoc5' and n_done >= 100 and (not ms.exists() or not cs.exists() or pd.read_csv(cs).n.max() != n_done):
            _cohort.aggregate(d, sorted(q.parent.name for q in d.glob('*/DONE')),
                              _ap.Namespace(metrics='psnr,ssim,lpips', steps=10000, kid_subsets=100, kid_subset_size=1000, seed=0), method)
        if not ms.exists() or not cs.exists() or pd.read_csv(cs).n.max() < 100:
            print('  all slices, not complete:', method, d); return
        m = pd.read_csv(ms)
        keep = ['step', 'n_subjects'] + [q for q in m.columns if q.endswith('_mean')]
        m = m[keep].rename(columns={q: q[:-5] for q in keep if q.endswith('_mean')})
        m.insert(0, 'holdout', 'none'); m.insert(0, 'C', 12); m.insert(0, 'method', method)
        curves.append(m)
    for method in ('gauss_pou', 'siren'):
        for _, d in P.baseline_dirs(method, 12, 'none', split='test')[-1:]:
            add(method, d)
    for method in ('metalearn', 'feat_grid_cohort'):
        for d in sorted((ALL / 'baselines' / method / 'compr_12').glob('test_ho-none_s*'))[-1:]:
            add(method, d)
    add('h2_posthoc5', ALL / 'posthoc5/compr_12/test_ho-none')
    if curves:
        pd.concat(curves).round(5).to_csv(o / 'curves.csv', index=False)
        print('wrote', o / 'curves.csv', sorted({c.method.iloc[0] for c in curves}))
    C.collect_guided(roots={'splat': ALL / 'posthoc_guided_splat'}, ho='none', tag='_all')
    C.collect_prior_only(root=ALL / 'posthoc_uncond', ho='none', tag='_all')


def collect():
    configure()
    RES.mkdir(parents=True, exist_ok=True)
    collect_ours()
    collect_methods()
    P.collect_baselines()                                                   # curves against the optimisation step (+ post-hoc fits)
    try:
        collect_allslices()
    except Exception as e:                                                  # still running
        print('  all slices:', type(e).__name__, e)
    f = RES / 'baselines_test/baselines_metrics.csv'                        # only cohorts with all 100 subjects
    b = pd.read_csv(f); part = b[b.n < 100]
    if len(part):
        print('  unfinished, left out of the curves:', [(r.method, r.holdout, int(r.n)) for r in part.itertuples()])
        b[b.n >= 100].to_csv(f, index=False)
        g = RES / 'baselines_test/baselines_curves.csv'; c = pd.read_csv(g)
        for r in part.itertuples():
            c = c[~((c.method == r.method) & (c.holdout == r.holdout) & (c.C == r.C))]
        c.to_csv(g, index=False)
    collect_weights()
    collect_ablation()
    collect_gen_steps()
    collect_times()
    C.collect_timing()
    C.collect_guided(); C.collect_prior_only(); C.collect_posthoc_steps()
    for f in (RES / 'guidance_sweep').glob('fitter_eval_*.json'):           # the notes of the collectors name the earlier evaluation
        d = json.load(open(f))
        d['note'] = d['note'].replace('h2 sampled', f'{RUN} sampled').replace('validation subjects', 'test subjects')
        json.dump(d, open(f, 'w'), indent=1)


# ---------------------------------------------------------------------------------------------------------------- tables

def tfmt(v):
    return '--' if v is None or pd.isna(v) else (f'{v:.0f}\\,s' if v >= 10 else (f'{v:.1f}\\,s' if v >= 0.95 else (f'{v:.2f}\\,s' if v >= 0.01 else '$<$\\,0.01\\,s')))


def times():
    f = RES / 'timing_a6000/timing.json'
    if not f.exists():
        return {}, 'no timing yet'
    tm = json.load(open(f))
    fin = {m: v['seconds'][-1] for m, v in tm['curves'].items()}
    s10 = tm.get('steps10', {})
    return dict(siren=fin.get('siren'), gauss_pou=fin.get('gauss_pou'), metalearn=fin.get('metalearn'), feat_grid_cohort=fin.get('feat_grid_cohort'),
                dmcvr=s10.get('dmcvr'), calid=s10.get('calid'), ours=s10.get('ours'), linear=s10.get('linear'),
                inr_prior=hyperdiff_seconds()), tm.get('note', '')


def hyperdiff_seconds():
    """HyperDiff's time for Table 1: median sampling time per subject of OUR run of the baseline's infer.py
    on the RTX A6000 with every other slice given and its HYPERDIFF_STEPS (25) Euler steps (hyperdiffusion/steps_sweep,
    100 test subjects; the same timing as its curve in the time figure). None while that run is missing."""
    import csv, statistics
    f = FINAL / f'hyperdiffusion/steps_sweep/every2_s{HYPERDIFF_STEPS.get(HYPERDIFF, 50)}/prior/metrics_subjects.csv'
    return statistics.median(float(r['train_seconds']) for r in csv.DictReader(open(f))) if f.exists() else None


def tables():
    configure()
    TAB.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(RES / 'generative_baselines/metrics_10steps.csv')
    by = {h: {r.method: r for _, r in d[d.holdout == h].iterrows()} for h in HOS}
    tm, _ = times()
    head = ['% Generated by scripts/analysis/final_results.py (final model h2_ot, step 436k; test split, 100 subjects).',
            '% Ours, DMCVR and CaLID: 10 sampling steps, one sample, no guidance. Best in bold, second best underlined.']
    # ---- Table 1
    b2 = by['stride2']
    a = marks(b2, HELD); b = marks({m: r for m, r in b2.items() if m != 'linear'}, LA)
    tv = {m: tm[m] for m in ORDER if tm.get(m) is not None and m != 'linear'}
    rk = sorted(tv, key=tv.get)
    comp = {'linear': 'none', 'dmcvr': 'none', 'calid': 'none'}
    L = head + [r'\begin{table}[t]', r'\centering',
                r'\caption{Reconstruction of withheld SAX slices and independently acquired', r'long-axis views (test set, 100 subjects, every other SAX slice given).',
                r'Compression: reconstruction parameters relative to the pixels of the', r'acquired stack. Time per subject on one RTX A6000. Best in bold,',
                r'second best underlined.}', r'\label{tab:main_results}', r'\resizebox{\linewidth}{!}{%', r'\begin{tabular}{lc cccc@{\hskip 12pt}ccccccc c}', r'\toprule',
                r'& & \multicolumn{4}{c}{Withheld SAX slices} & \multicolumn{7}{c}{Long-axis views} & \\', r'\cmidrule(lr){3-6}\cmidrule(lr){7-13}',
                r'& & & & & & \multicolumn{4}{c}{PSNR $\uparrow$} & & & & \\', r'\cmidrule(lr){7-10}',
                r'Method & Compr. & PSNR $\uparrow$ & SSIM $\uparrow$ & LPIPS $\downarrow$ & FID $\downarrow$ & 2ch & 3ch & 4ch & all & SSIM $\uparrow$ & LPIPS $\downarrow$ & FID $\downarrow$ & Time $\downarrow$ \\']
    for m in ORDER:
        if m not in b2:
            L.append(f'% {PLAIN[m]}: not evaluated yet'); continue
        if m in ('linear', 'siren', 'metalearn', 'dmcvr'):
            L.append(r'\midrule')
        t = tfmt(tm.get(m))
        t = rf'\textbf{{{t}}}' if rk and m == rk[0] else (rf'\underline{{{t}}}' if len(rk) > 1 and m == rk[1] else t)
        la = ' & '.join(b[m, k] for k in LA) if m != 'linear' else ' & '.join(['--'] * len(LA))
        L.append(f"{CITE[m]} & {comp.get(m, chr(49) + chr(50) + chr(92) + ',' + chr(92) + '%')} & " + ' & '.join(a[m, k] for k in HELD) + f' & {la} & {t} ' + r'\\')
    L += [r'\bottomrule', r'\end{tabular}}', r'\end{table}']
    if 'inr_prior' in b2:
        L += ['', '% HyperDiff: our generative model trained on SIREN weights (HyperDiffusion-style), prior only: one sample, no fitting step.',
              f'% Run {HYPERDIFF} of the compression study: {HYPERDIFF_NOTE[HYPERDIFF]},',
              f'% {HYPERDIFF_STEPS.get(HYPERDIFF, 50)} sampling steps instead of 10 (the step count of its in-training validation). Time: our run of',
              '% its inference on the same RTX A6000 (hyperdiffusion/steps_sweep), median over the 100 test subjects.']
    if tm.get('ours') and tm.get('gauss_pou'):
        L += ['', f"% Macros of the text, from this table's timing: \\runtime = {tm['ours']:.2f} (ours, 10 steps), \\optruntime = {tm['gauss_pou']:.0f} "
                  f"(Gaussian fitting), \\speedup = {tm['gauss_pou'] / tm['ours']:.0f}"]
    f = RES / 'h2_test/heldout_stride2.json'
    if f.exists():
        t = json.load(open(f))['target_fit']; c = json.load(open(RES / 'h2_test/heldout_stride2_cohort.json'))
        L += ['% For reference, the target fits of the same subjects (they saw every SAX slice): withheld PSNR '
              f"{t['psnr_holdout']['mean']:.2f}, SSIM {t['ssim_holdout']['mean']:.3f}, LPIPS {t['lpips_holdout']['mean']:.3f}; long-axis PSNR "
              f"{t['psnr_la']['mean']:.2f}, SSIM {t['ssim_la']['mean']:.3f}, LPIPS {t['lpips_la']['mean']:.3f}, FID {c['target_fit/fid_la']:.1f}"]
    (TAB / 'tab_main_results.tex').write_text('\n'.join(L) + '\n')
    # ---- sparsity table
    L = head + [r'\begin{table}[h]', r'\centering', r'\caption{Every second, third and fourth SAX slice given (test set, 100 subjects):',
                r'withheld SAX slices and long-axis views. Best per block in bold, second best', r'underlined.}', r'\label{tab:sparsity_full}',
                r'\resizebox{\linewidth}{!}{%', r'\begin{tabular}{llcccc@{\hskip 12pt}ccccccc}', r'\toprule',
                r'& & \multicolumn{4}{c}{Withheld SAX slices} & \multicolumn{7}{c}{Long-axis views} \\', r'\cmidrule(lr){3-6}\cmidrule(lr){7-13}',
                r'& & & & & & \multicolumn{4}{c}{PSNR $\uparrow$} & & & \\', r'\cmidrule(lr){7-10}',
                r'Given & Method & PSNR $\uparrow$ & SSIM $\uparrow$ & LPIPS $\downarrow$ & FID $\downarrow$ & 2ch & 3ch & 4ch & all & SSIM $\uparrow$ & LPIPS $\downarrow$ & FID $\downarrow$ \\']
    for h in HOS:
        L.append(r'\midrule')
        a = marks(by[h], HELD); b = marks({m: r for m, r in by[h].items() if m != 'linear'}, LA)
        first = True
        for m in ORDER:
            if m not in by[h]:
                L.append(f'% {HNAME[h]}, {PLAIN[m]}: not evaluated yet'); continue
            la = ' & '.join(b[m, k] for k in LA) if m != 'linear' else ' & '.join(['--'] * len(LA))
            L.append(f"{HNAME[h] if first else '':9s} & {PLAIN[m]} & " + ' & '.join(a[m, k] for k in HELD) + ' & ' + la + r' \\')
            first = False
    L += [r'\bottomrule', r'\end{tabular}}', r'\end{table}']
    (TAB / 'tab_sparsity_full.tex').write_text('\n'.join(L) + '\n')
    # ---- ablation table
    f = RES / 'ablation_ladder.json'
    if f.exists():
        lad = json.load(open(f))
        # PSNR, LPIPS and FID on the observed slices, the withheld slices and the long-axis views (FID pooled over the cohort:
        # the renders of a group against the acquired SAX slices, or long-axis views, of the 100 subjects)
        keys = ['psnr', 'lpips', 'fid_recon', 'psnr_holdout', 'lpips_holdout', 'fid_holdout', 'psnr_la', 'lpips_la', 'fid_la']
        rows = {r['id']: r for r in lad['ladder']}
        mk = marks(rows, keys)
        bold = lambda c: c.replace(r'\underline{', '').rstrip('}') if c.startswith(r'\underline{') else c       # the paper's table marks the best only
        L = ['% Generated by scripts/analysis/final_results.py (test split, 100 subjects, every other SAX slice withheld; one sample, 50 sampling',
             '% steps, no guidance; each run at its last checkpoint). Checkpoint steps: ' + ', '.join(f"({r['id']}) {r['step'] // 1000}k" for r in lad['ladder']) + '.',
             '% Row (e): the configuration of the final model with independent noise pairing (h2_final; its stored configuration differs from',
             '% the final model only in the pairing). Row (f): the final model.',
             '% FID: pooled over the cohort, the renders of each group against the acquired SAX slices (observed, withheld) or the acquired',
             '% long-axis views of the 100 subjects.',
             r'\begin{table}[t]', r'\centering',
             r'\caption{Ablation of the model components on the test set (100 subjects, every other short-axis slice withheld, no guidance).}',
             r'\label{tab:ablation}', r'\resizebox{\linewidth}{!}{%', r'\begin{tabular}{@{}llccc@{\hskip 12pt}ccc@{\hskip 12pt}ccc@{}}', r'\toprule',
             r' & & \multicolumn{3}{c}{Observed SAX} & \multicolumn{3}{c}{Withheld SAX} & \multicolumn{3}{c}{LAX} \\',
             r'\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(l){9-11}',
             r' & Change & PSNR $\uparrow$ & LPIPS $\downarrow$ & FID $\downarrow$ & PSNR $\uparrow$ & LPIPS $\downarrow$ & FID $\downarrow$ & PSNR $\uparrow$ & LPIPS $\downarrow$ & FID $\downarrow$ \\',
             r'\midrule']
        for r in lad['ladder']:
            L.append(f"({r['id']}) & {r['adds']:36s} & " + ' & '.join(bold(mk[r['id'], k]) for k in keys) + r' \\')
        L += [r'\bottomrule', r'\end{tabular}}', r'\end{table}']
        e = lad.get('earlier_row_e')
        if e:
            L += ['', '% The earlier row (e) on the same test subjects, for reference (independent pairing, rendering-loss weight 50, step 482k):',
                  '% (e) & + photometric terms & ' + ' & '.join(num(e[k], k) for k in keys) + r' \\']
        (TAB / 'tab_ablation.tex').write_text('\n'.join(L) + '\n')
    # ---- the weight sweep as a table (the numbers behind Fig. variability; not a table of the paper)
    f = RES / 'render_weight/render_weight.json'
    if f.exists():
        cols = [('psnr', 2), ('psnr_holdout', 2), ('ssim_holdout', 3), ('lpips_holdout', 3), ('fid_holdout', 1), ('psnr_la', 2), ('fid_la', 1)]

        def block(w, v, note):
            B = [r'\midrule', rf'\multicolumn{{12}}{{l}}{{\textit{{{note}}}}} \\']
            for r in w.values():
                q = v.get(r['label'], {})
                name = {'150sweep': "150 (sweep run)", '150indep': '150 (independent pairing)'}.get(r['label'], r['label'])
                B.append(f"{name} & {r['step'] / 1000:.0f}k & " + ' & '.join(f"{r[k]:.{n}f}" for k, n in cols) + ' & '
                         + ' & '.join(f"{q[k] * 1e3:.2f}" if k in q else '--' for k in ('var', 'rest', 'mse')) + r' \\')
            return B
        g = RES / 'render_weight/variance_decomposition.json'
        L = ['% Numbers behind Fig. variability (not a table of the paper): the rendering-loss weight sweep with Hungarian pairing on the test',
             '% split (100 subjects, every other slice withheld, one sample, 50 sampling steps; variance, remainder (squared bias + irreducible)',
             '% and squared error per voxel in 1e-3, from 4 samples per subject).',
             '% Block 1 is what the figure shows: all runs at a common training length (131,072 steps; the final model at 130,000), so the weight',
             '% is the only difference; * = runs still training, interim checkpoints. Block 2: every run at its last checkpoint (the final model',
             '% as in the tables).',
             r'\begin{tabular}{lrcccccccccc}', r'\toprule',
             r'$\alpha$ & steps & PSNR obs. & PSNR withheld & SSIM & LPIPS & FID & PSNR LAX & FID LAX & variance & remainder & squared error \\']
        L += block(json.load(open(f)), json.load(open(g)) if g.exists() else {}, 'Common training length (Fig.~\\ref{fig:variability})')
        f2, g2 = RES / 'render_weight/render_weight_latest.json', RES / 'render_weight/variance_decomposition_latest.json'
        if f2.exists():
            L += block(json.load(open(f2)), json.load(open(g2)) if g2.exists() else {}, 'Last checkpoint of every run')
        L += [r'\bottomrule', r'\end{tabular}']
        (TAB / 'numbers_weight_sweep.tex').write_text('\n'.join(L) + '\n')
    for f in sorted(TAB.glob('*.tex')):
        print(f'---- {f}'); print(f.read_text())


def status():
    configure()
    done = lambda f: 'done' if Path(f).exists() else '....'
    nsub = lambda f: int(pd.read_csv(f).n.max()) if Path(f).exists() else 0
    for ho in HOS:
        print(ho, {m: nsub(d / 'cohort_summary.csv') for m, d in method_dirs(ho).items()})
    print('ours 50 steps', {d.name: done(d / 'summary.json') for d in sorted((FINAL / 'ours').glob('test_*_s50'))}, 'steps sweep', done(FINAL / 'ours/steps_sweep.json'))
    print('weight sweep, common length', {l: done(FINAL / f"pd_matched/test_{l.rstrip('*')}/summary.json") for _, l, _ in PD_RUNS}, 'variance', done(FINAL / 'pd_matched/variance_decomposition.json'))
    print('weight sweep, last checkpoints', {r: done(FINAL / f'pd/test_{r}/summary.json') for r, _ in PD_LATEST[:6] + PD_LATEST[7:8]}, 'variance', done(FINAL / 'pd/variance_decomposition.json'))
    print('ablation', {r: done(FINAL / f'ablation/test_{r}/summary.json') for _, _, r in LADDER[:-1]})
    for name, root, pat in (('post-hoc fits', FINAL, 'posthoc*'), ('guided', FINAL / 'posthoc_guided_splat', 'inner*'), ('prior only', FINAL / 'posthoc_uncond', 'none_*')):
        print(name, {d.name: len(list(d.glob('compr_12/test_ho-stride2/*/DONE'))) for d in sorted(root.glob(pat)) if (d / 'compr_12').exists()})


# the figures of the paper: name in the paper's figures/ folder <- file produced here
FIGURES = [('figure1.png', 'assets/figure1/final/figure1.png'), ('time_quality.pdf', OUT / 'time_quality.pdf'),
           ('qualitative.png', FINAL / 'qual_v4_100_B_init_rls50_eulerSteps25/qual_methods_stride2_D.png'), ('variability_tradeoff.pdf', OUT / 'variability_tradeoff.pdf'),
           ('variability_tradeoff_fid.pdf', OUT / 'variability_tradeoff_fid.pdf'), ('variability_weights.png', FINAL / 'qual_matched/qual_weights_D.png'),
           # variability_combined.pdf (Fig. 4 + image grid in one file) left out: two separate figures
           ('pairing_mechanism.pdf', OUT / 'pairing_mechanism.pdf'), ('pairing_mechanism_app.pdf', OUT / 'pairing_mechanism_app.pdf'),
           ('app_attention_queries_independent.png', OUT / 'app_attention_queries_independent.png'),
           ('app_sparsity.pdf', OUT / 'app_sparsity.pdf'), ('app_slices_sweep.pdf', OUT / 'app_slices_sweep.pdf'),
           ('posthoc_steps.png', OUT / 'posthoc_steps.png'), ('guidance-fit.png', OUT / 'posthoc_fit.png'),
           ('app_attention.pdf', OUT / 'app_attention.pdf'), ('app_attention_queries.png', OUT / 'app_attention_queries.png'),
           ('pca_render_A.png', FINAL / 'pca/pca_render_A.png'), ('app_downstream.png', OUT / 'app_downstream.png'),
           ('app_qualitative_A.png', FINAL / 'qual_v4_100_B_init_rls50_eulerSteps25/qual_methods_stride2_A.png'),
           ('app_qualitative_F.png', FINAL / 'qual_v4_100_B_init_rls50_eulerSteps25/qual_methods_stride2_F.png'),
           ('app_qualitative_every3.png', FINAL / 'qual_v5_sparse/qual_methods_stride3_D.png'),
           ('app_qualitative_every4.png', FINAL / 'qual_v5_sparse/qual_methods_stride4_D.png')]   # every 3rd / 4th without DMCVR, with HyperDiff since 2026-12-12 (our runs of the baseline's inference)


def pack(name='final_results_h2ot_test', without=''):
    """tables/*.tex and figures/ (named as in the paper) -> <name>.zip in runs/final_eval/delivery."""
    import zipfile
    d = FINAL / 'delivery' / name
    if d.exists():
        shutil.rmtree(d)
    (d / 'tables').mkdir(parents=True); (d / 'figures').mkdir()
    for f in sorted(TAB.glob('*.tex')):
        shutil.copy(f, d / 'tables' / f.name)
    missing = []
    for dst, src in FIGURES:
        if dst in without.split(','):
            missing.append(dst + ' (left out)'); continue
        if Path(src).exists():
            shutil.copy(src, d / 'figures' / dst)
        else:
            missing.append(dst)
    z = d.parent / f'{name}.zip'
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(d.rglob('*')):
            if f.is_file():
                zf.write(f, f.relative_to(d.parent))
    print('wrote', z, f'{z.stat().st_size / 1e6:.1f} MB;', len(list((d / 'figures').iterdir())), 'figures,', len(list((d / 'tables').iterdir())), 'tables; missing:', missing)


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if what == 'status':
        status()
    if what in ('collect', 'all'):
        collect()
    if what in ('tables', 'all'):
        tables()
    if what == 'pack':
        pack(*sys.argv[2:4])
    if what in ('charts', 'all'):
        configure(); C.style()
        for fn in sys.argv[2:] or ['time_quality', 'posthoc_fit', 'posthoc_steps', 'variability_tradeoff', 'variability_tradeoff_fid', 'variability_combined', 'sparsity', 'slices_sweep', 'attention',
                                   'attention_queries', 'downstream_comparable', 'rope_channels']:
            try:
                if fn == 'variability_tradeoff_fid':
                    C.variability_tradeoff('fid')
                elif fn == 'time_quality_guidance':                         # variant: the dashed line is ours + guidance (timed on the A6000)
                    C.TQ_GUIDE_TIMING = FINAL / 'timing_guidance/timing_guidance.json'
                    C.time_quality(name='time_quality_guidance', refine='guidance')
                elif fn == 'variability_combined':                          # (a), (b) and the image grid of the sweep as (c) in one file
                    C.variability_tradeoff(grid=FINAL / 'qual_matched/qual_weights_D.png')
                else:
                    getattr(C, fn)(**({'name': RUN} if fn == 'attention_queries' else {}))
            except Exception as e:                                          # an evaluation that is not there yet
                print(f'{fn}: {type(e).__name__}: {e}')
