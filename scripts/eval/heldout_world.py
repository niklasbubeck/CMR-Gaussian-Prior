"""Held-out SAX slices on the world-space data, with the repository's evaluation conventions (cardiac_eval): condition
a trained prior on the kept slices of a subject, render its sample at every plane of the shared evaluation and score
it like the INR baselines and the Gaussian fits are scored.

Protocol (--holdout, cardiac_eval.holdout; default every2: every other SAX slice is held out, so each held-out
slice has acquired neighbours and a ground truth; stride<K>: 1 slice in every K kept; keep<N> for the older keep-k
protocol). Per subject:
  <run name>   each --runs checkpoint (EMA weights): one sample (fixed --seed, --steps Euler steps, the run's
               photometric terms), conditioned on the kept slices
  target_fit   the subject's own target fit (the ceiling: it saw every slice)
  linear       intensity interpolation between the kept neighbours: the *_holdout_linear columns of every method
Rendering: the fitters' forward model (gaussian_splatting_chol.implemented.render: partition of unity over the 32
nearest Gaussians, every plane through its own slice-profile PSF). Metrics (cardiac_eval.evaluation.Evaluator):
PSNR over the sampling region; SSIM, LPIPS and the FID / KID features on whole images black outside it; on the kept
slices (psnr, ...), the held-out ones (*_holdout), the long-axis views (*_la) and, FID / KID only, the planes
halfway between slices (*_interp); psnr_vs_target: the sample against the target fit's render, held-out slices.

Output (the layout of the single-subject cohorts, per method):
  <out>/<method>/<subject>/log_eval.csv, features_final.pt, DONE
  <out>/<method>/metrics_subjects.csv, metrics.csv, cohort_summary.csv   mean / std over subjects, FID / KID pooled
  <out>/montages/<subject>.png, _la.png, _interp.png                      GT | each method, labelled, PSNR burnt in
  <out>/summary.md, summary.json                                          methods side by side
<out> defaults to <first run>/eval_<split>_<holdout>. W&B: one run per evaluated checkpoint, in its training run's
group (generative_prior/<dataset>/<run>), tagged eval: eval/<metric> (+ _std), eval/target_<metric>, the montages.

    python scripts/eval/heldout_world.py --runs runs/e1_world --subjects 100
    python scripts/eval/heldout_world.py --summarize runs/e1_world/eval_test_every2
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch

from cardiac_eval import cohort, files
from cardiac_eval import metrics as ce
from cardiac_eval.evaluation import add_eval_args, make_extractors
from cardiac_eval.holdout import Holdout
from cardiac_eval.sax import parse_la_views
from cardiac_eval.wandb_log import WandbRun, add_wandb_args
from gaussgen.generative_prior.cardiac import slice_render as sr
from gaussgen.generative_prior.cardiac.conditioning import SliceConditioner
from gaussgen.generative_prior.cardiac.data_world import WorldGaussianDataset
from gaussgen.generative_prior.cardiac.logging import BASELINE, experiment
from gaussgen.generative_prior.cardiac.probe_world import DEFAULT_HOLDOUT, WorldSubject, sample_prior
from gaussgen.generative_prior.flow.guidance import ParameterNormaliser
from gaussgen.generative_prior.model.config import FRGConfig
from gaussgen.generative_prior.model.dit import FRGDenoiser

TARGET = 'target_fit'


def run_dir_of(path: Path) -> Path:
    """The training run of a run folder or of one of its checkpoint files (checkpoint.pt, best.pt,
    checkpoints/step_<s>.pt)."""
    path = Path(path)
    if path.is_file():
        return path.parent.parent if path.parent.name == 'checkpoints' else path.parent
    return path


def load_run(path: Path, dev, ema: bool = True) -> dict:
    """A run folder (its checkpoint.pt) or a checkpoint file; named <run> or <run>_<checkpoint stem>."""
    path = Path(path)
    ck_file = path if path.is_file() else path / 'checkpoint.pt'
    ck = torch.load(ck_file, map_location='cpu', weights_only=False)
    saved = ck['cfg']
    if saved.get('layout') != 'chol':
        raise SystemExit(f'{path}: not a world-space run (layout {saved.get("layout")!r})')
    cfg = FRGConfig()
    for k, v in saved.items():
        setattr(cfg, k, v)
    cfg.cfg_scale = 1.0
    b = saved['blocks']
    ckw = dict(coord_dim=b['coord_dim'], use_intensity=b['use_intensity'], patch_size=b['patch_size'],
               patch_dim=b['patch_dim'])
    cond = (SliceConditioner.with_dino(cfg, **ckw) if b['encoder'] == 'dinov2'
            else SliceConditioner(cfg, encoder=b['encoder'], **ckw))
    den = FRGDenoiser(cfg)
    den.load_state_dict(ck['denoiser']); cond.load_state_dict(ck['cond'])
    if ema and ck.get('ema'):
        sh = ck['ema']['shadow']
        den.load_state_dict(sh['denoiser'], strict=False); cond.load_state_dict(sh['cond'], strict=False)
    stats = (torch.tensor(saved['stats_mean']), torch.tensor(saved['stats_std']))
    if cfg.rope:
        den.set_position_stats(*stats)
    name = path.name if path.is_dir() else f'{run_dir_of(path).name}_{path.stem}'
    return dict(name=name, path=run_dir_of(path), den=den.to(dev).eval(), cond=cond.to(dev).eval(), cfg=cfg, stats=stats,
                step=int(ck['step']))


def apply_prior_xyz(runs: list, a) -> None:
    """--prior-xyz: override every run's sampler start (default: each run's own, from its checkpoint). statistics on
    a checkpoint without the soft box fits it on the training fits (--world-gaussians / --world-images when given,
    e.g. a local copy, else the run's)."""
    if not getattr(a, 'prior_xyz', None):
        return
    for r in runs:
        c = r['cfg']
        c.prior_xyz = a.prior_xyz
        if a.prior_xyz == 'statistics' and getattr(c, 'prior_box_h', None) is None:
            tr = WorldGaussianDataset(getattr(a, 'world_gaussians', None) or c.world_gaussians,
                                      getattr(a, 'world_images', None) or c.world_images, 'train',
                                      image_size=c.image_size, stats=r['stats'])
            c.prior_box_h, c.prior_box_s = tr.centre_soft_box()
        print(f"  {r['name']}: prior xyz {c.prior_xyz}"
              + (f" (soft box h {[round(x, 2) for x in c.prior_box_h]}, s {[round(x, 2) for x in c.prior_box_s]})"
                 if c.prior_xyz == 'statistics' else ''), flush=True)


def add_prior_xyz_args(p) -> None:
    p.add_argument('--prior-xyz', default=None, choices=('statistics', 'gaussian'),
                   help="the centre channels of the sampler's start at t = 0 (flow/matching.py sampler_start): "
                        "statistics = the data-driven soft box alone, gaussian = the plain "
                        "training prior noise; default: each run's own")


def guidance_fn(run: dict, dev):
    """The run's photometric guidance for one conditioning sample (None for runs without gradient channels)."""
    cfg = run['cfg']
    if not cfg.concat_render_grad:
        return None

    def fn(sample):
        rend = sr.renderer_from_batch({'geometry': sample['geometry'][None].to(dev),
                                       'slices': sample['slices'][None].to(dev),
                                       'region': sample['region'][None].to(dev)}, max_points=20000)
        return sr.CardiacGuidance(cfg, renderer=rend, normaliser=ParameterNormaliser(*run['stats']).to(dev),
                                  use_cfg=False)
    return fn


def run(a):
    dev = torch.device('cuda')
    runs = [load_run(Path(r), dev, ema=not a.raw) for r in a.runs]
    c0 = runs[0]['cfg']
    for r in runs[1:]:
        if r['cfg'].world_gaussians != c0.world_gaussians:
            raise SystemExit('runs trained on different target datasets: evaluate them separately')
        if r['name'] in [q['name'] for q in runs if q is not r] or r['name'] == TARGET:
            raise SystemExit(f'run folder names must be distinct (and not {TARGET})')
    for r in runs:
        r['cfg'].n_sampling_steps = a.steps
        r['cfg'].lambda_pg = a.lambda_pg
    apply_prior_xyz(runs, a)
    ds = WorldGaussianDataset(a.world_gaussians or c0.world_gaussians, a.world_images or c0.world_images, a.split,
                              image_size=c0.image_size, stats=runs[0]['stats'], semantic_lmdb=c0.semantic_lmdb,
                              semantic_dims=int(c0.semantic_dims or 0), fits_root=a.fits_root)
    sr.set_layout('chol', ds.length_scale_mm, ds.min_scale_mm, ds.max_scale_mm, additive=ds.additive)
    # The photometric terms of sampling (gradient channels, guidance) render as the run was trained
    # (cfg.render_psf); the evaluation itself always renders through the dataset's PSF.
    sr.set_psf(bool(getattr(c0, 'render_psf', False)), 8.0, ds.length_scale_mm)
    sr.set_render_method(getattr(c0, 'render_method', ds.render_method))
    hold = Holdout(a.holdout)
    out = Path(a.out) if a.out else run_dir_of(Path(a.runs[0])) / f'eval_{a.split}_{hold.spec}'
    out.mkdir(parents=True, exist_ok=True)
    want = [m.strip() for m in a.metrics.split(',') if m.strip()]
    extractors = make_extractors(a, dev) or None
    lpips_net = ce.LPIPS(dev) if 'lpips' in want else None
    picked = [s for s in ds.ids if not hold or hold.held(ds.conditioning(s)['n_slices'])][:a.subjects]
    methods = {**{r['name']: r['step'] for r in runs}, TARGET: 0}
    files.write_json(dict(args=vars(a), methods=methods, subjects=len(picked), holdout=hold.value,
                          dataset=str(ds.gauss_root)), out / 'config.json')
    print(f'{len(picked)} {a.split} subjects, hold-out {hold.spec}; runs '
          + ', '.join(f"{r['name']}@{r['step']}" for r in runs) + f' -> {out}', flush=True)
    media = {}
    for i, sid in enumerate(picked):
        if all(cohort.done_step(out / m / sid) == st for m, st in methods.items()):
            continue
        t0 = time.time()
        ws = WorldSubject(ds, sid, dev, hold.value, want, parse_la_views(a.la_views), lpips_net, extractors,
                          fid_batch=a.fid_batch, kid_subsets=a.kid_subsets, kid_subset_size=a.kid_subset_size,
                          seed=a.seed)
        e = ds.conditioning(sid)
        renders = []
        for r in runs:
            gen = sample_prior(r['den'], r['cond'], r['cfg'], ds, e, ws.kept, dev, guidance_fn(r, dev), a.seed,
                               stats=r['stats'])
            renders.append((r['name'], ws.render_of(gen)))
        renders.append((TARGET, ws.target()))
        rows = {}
        for name, rend in renders:
            sd = out / name / sid
            sd.mkdir(parents=True, exist_ok=True)
            (sd / 'log_eval.csv').unlink(missing_ok=True)
            rows[name] = dict(step=methods[name], **ws.evaluate(rend), psnr_vs_target=ws.psnr_vs_target(rend))
            files.CSVLog(sd / 'log_eval.csv').write(rows[name])
            if ws.ev.extractors:
                files.atomic_save(cohort.feature_record(ws.ev), sd / cohort.FEATURES)
            cohort.mark_done(sd, methods[name], 0.0)
        if a.montage_subjects < 0 or i < a.montage_subjects:
            media[sid] = ws.montages([(n.replace('_', ' '), r) for n, r in renders], out / 'montages' / sid,
                                     f'{sid}: prior conditioned on {len(ws.kept)} of {len(ws.kept) + len(ws.held)} '
                                     f'slices ({hold.spec})')
        keys = [k for k in ('psnr', 'psnr_holdout', 'psnr_la') if k in rows[TARGET]]
        print(f'  [{i + 1}/{len(picked)}] {sid}  {time.time() - t0:.0f} s  | ' + '  '.join(
            f"{n}: " + ' '.join(f"{k} {row[k]:.2f}" for k in keys) for n, row in rows.items())
            + (f"  linear: psnr_holdout {rows[TARGET]['psnr_holdout_linear']:.2f}"
               if 'psnr_holdout_linear' in rows[TARGET] else ''), flush=True)
        del ws
    summaries = {}
    for name, step in methods.items():
        agg = argparse.Namespace(metrics=a.metrics, steps=step, kid_subsets=a.kid_subsets,
                                 kid_subset_size=a.kid_subset_size, seed=a.seed)
        summaries[name] = cohort.aggregate(out / name, picked, agg, f'{BASELINE} {name}: {out.name}')
    summarize(out)
    for r in runs:
        log_wandb(a, r, out, hold, summaries.get(r['name']), summaries.get(TARGET), media,
                  a.world_gaussians or c0.world_gaussians)


def log_wandb(a, r: dict, out: Path, hold: Holdout, summary, target, media: dict, dataset) -> None:
    """One W&B run per evaluated checkpoint, in its training run's group (module docstring)."""
    if summary is None:
        return
    idf = out / r['name'] / 'wandb_id.txt'
    exp = experiment(dataset, r['path'])
    wb = WandbRun(project=a.wandb_project, entity=a.wandb_entity, group=a.wandb_group or exp, job_type=BASELINE,
                  name=f"{exp.split('/', 1)[1]}/{out.name}",
                  tags=[BASELINE, 'eval', *exp.split('/')[1:], a.split, hold.spec, *(['images'] if media else []),
                        *(t for t in a.wandb_tags.split(',') if t)],
                  run_id=idf.read_text().strip() if idf.exists() else None, mode=a.wandb, dir=out / r['name'],
                  step_metric='step',
                  config=dict(vars(a), baseline=BASELINE, experiment=exp, run_dir=str(r['path']), eval_dir=str(out),
                              model_step=r['step'], holdout=hold.value))
    if wb.id:
        idf.write_text(wb.id)
    log = {'step': r['step']}
    for prefix, s in (('', summary), ('target_', target)):
        for _, row in (s.iterrows() if s is not None else ()):
            if pd.notna(row['mean']):
                log[f"eval/{prefix}{row['metric']}"] = float(row['mean'])
                if row['statistic'] == 'over subjects' and pd.notna(row.get('std')):
                    log[f"eval/{prefix}{row['metric']}_std"] = float(row['std'])
    for sid, f in media.items():
        log.update(wb.media(f, sid, f"{r['name']} @ step {r['step']}, {hold.spec}"))
    wb.log(log)
    wb.finish()


def summarize(d: Path):
    """summary.md / summary.json of an evaluation folder: the methods' cohort_summary.csv side by side, + linear."""
    cols = {}
    for f in sorted(d.glob('*/cohort_summary.csv')):
        s = pd.read_csv(f).set_index('metric')
        cols[f.parent.name] = s
    if not cols:
        raise SystemExit(f'{d}: no <method>/cohort_summary.csv')
    order = [m for m in cols if m != TARGET] + ([TARGET] if TARGET in cols else [])
    first = cols[order[0]]
    lin = {k.replace('_linear', ''): first.loc[k] for k in first.index if '_linear' in k}
    metrics = [k for k in first.index if '_linear' not in k and k not in ('train_seconds',)]
    n = int(first['n'].max())

    def cell(r):
        if r is None or pd.isna(r['mean']):
            return ''
        return f"{r['mean']:.4g}" + (f" ± {r['std']:.2g}" if r['statistic'] == 'over subjects' and pd.notna(r['std'])
                                     else ' (pooled)' if r['statistic'] == 'pooled' else '')

    lines = [f'Prior on held-out SAX slices, world data: {n} subjects (cardiac_eval conventions: [0, 1], PSNR over '
             f'the sampling region, SSIM / LPIPS / FID / KID on whole images black outside it; mean ± std over '
             f'subjects, FID / KID pooled). psnr / ssim / lpips: the conditioning slices; *_holdout: the held-out '
             f'ones; linear: interpolation between the kept neighbours.', '',
             '| metric | linear | ' + ' | '.join(order) + ' |', '|---|---|' + '---|' * len(order)]
    table = {}
    for m in metrics:
        row = [cell(lin.get(m))] + [cell(cols[o].loc[m]) if m in cols[o].index
                                    and not (o == TARGET and m == 'psnr_vs_target') else '' for o in order]
        lines.append(f'| {m} | ' + ' | '.join(row) + ' |')
        if m in lin:
            table[f'linear/{m}'] = float(lin[m]['mean'])
        for o in order:
            if m in cols[o].index and pd.notna(cols[o].loc[m, 'mean']) and abs(cols[o].loc[m, 'mean']) != float('inf'):
                table[f'{o}/{m}'] = float(cols[o].loc[m, 'mean'])
    txt = '\n'.join(lines)
    print(txt)
    (d / 'summary.md').write_text(txt + '\n', encoding='utf-8')
    json.dump(table, open(d / 'summary.json', 'w'), indent=1)
    print(f'wrote {d / "summary.md"}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runs', nargs='+', default=[],
                   help='training run folders (their checkpoint.pt) or checkpoint files (e.g. <run>/checkpoints/'
                        'step_0065536.pt, <run>/best.pt)')
    p.add_argument('--split', default='test')
    p.add_argument('--holdout', default=DEFAULT_HOLDOUT,
                   help='hold-out protocol (cardiac_eval.holdout): every<K>, stride<K>, keep<N> or none. '
                        'Default: %(default)s')
    p.add_argument('--subjects', type=int, default=100, help='the first N subjects of the split. Default: %(default)s')
    p.add_argument('--steps', type=int, default=50, help='Euler steps. Default: %(default)s')
    p.add_argument('--lambda-pg', type=float, default=0.0,
                   help="photometric guidance scale of the Euler step, for every run (overrides the checkpoint's; "
                        "the gradient channels are used regardless). Default: %(default)s")
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--raw', action='store_true', help='raw weights instead of the EMA')
    add_prior_xyz_args(p)
    p.add_argument('--la-views', default='2ch,3ch,4ch', help="long-axis views to evaluate ('none': SAX only)")
    p.add_argument('--montage-subjects', type=int, default=-1,
                   help='subjects (the first N; -1 = all) whose montages are saved and logged')
    p.add_argument('--world-gaussians', default=None, help='default: the dataset the first run was trained on')
    p.add_argument('--fits-root', default=None,
                   help="folder of the split's fits (<eid>/gaussians.npz) when they are not in the dataset folder, "
                        'e.g. compression_results/single_subject/gauss_pou/compr_12/val_ho-none (K = 1024); the '
                        "forward model still comes from the dataset folder's config.json")
    p.add_argument('--world-images', default=None, help='default: the image root the first run was trained on')
    p.add_argument('--out', default=None, help='default: <first run>/eval_<split>_<holdout>')
    p.add_argument('--summarize', default=None, help='only rewrite summary.md / summary.json of this folder')
    add_eval_args(p)
    add_wandb_args(p.add_argument_group('Weights & Biases'))
    a = p.parse_args()
    summarize(Path(a.summarize)) if a.summarize else run(a)
