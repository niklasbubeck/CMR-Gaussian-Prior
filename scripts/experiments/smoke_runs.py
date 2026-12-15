"""Smoke-test every run of configs/experiment_runs.csv: a short training with exactly the run's flags (on a small
data subset, small batch, a few probes), then the held-out evaluation (scripts/eval/heldout_world.py, every other slice held out).
Then a batch-size sweep: a few steps at the run's largest sequence (fixed --n-views slices) for growing batch
sizes until out of memory, recording steps/s and peak memory per batch size.
Runs are spread over the given GPUs, one at a time per GPU, or one per Slurm task (--task, slurm/smoke_runs.sbatch).
Results: <out>/results.csv, per run <out>/<run_id>/ (result.json, bsweep.csv).

    python scripts/experiments/smoke_runs.py --gpus 0 1 --steps 1000
    python scripts/experiments/smoke_runs.py --gpus 0 --only e1 e1_L
    sbatch --array=0-17 slurm/smoke_runs.sbatch          # one row per task; then:
    python scripts/experiments/smoke_runs.py --collect
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

SMOKE = ('--world-limit {limit} --batch-size {batch} --probe-every {probe} --probe-subjects 4 --probe-steps 10 '
         '--probe-splits val --val-every {probe} --ckpt-every {steps} --log-every 50 --sample-every 0 '
         '--num-workers 4 --no-wandb')


def smoke_args(args: str, a) -> str:
    """The run's own flags, with the data-scaling subset shrunk to fit the smoke subset (same ratios)."""
    def shrink(m):
        return f'--train-subjects {max(8, int(m.group(1)) * a.limit // 12000)}'
    return re.sub(r'--train-subjects (\d+)', shrink, args)


def last(pattern: str, text: str):
    m = re.findall(pattern, text)
    return float(m[-1]) if m else None


SWEEP = ('--no-random-views --steps {steps} --log-every 10 --world-limit {limit} --probe-every 0 --val-every 0 '
         '--ckpt-every 0 --sample-every 0 --no-final-eval --num-workers 4 --no-wandb')


def batch_sweep(row, env, a, d):
    """Steps/s and peak memory at the largest slice count, for growing batch sizes until OOM."""
    rows = []
    args = re.sub(r'--train-subjects \d+', '', row['args'])
    for b in a.sweep:
        o = d / 'bsweep' / f'b{b}'
        o.mkdir(parents=True, exist_ok=True)
        cmd = (f'{sys.executable} -m gaussgen.generative_prior.scripts.train_cardiac {args} --out {o} '
               f'--batch-size {b} ' + SWEEP.format(steps=a.sweep_steps, limit=max(a.limit, 2 * b)))
        with open(o / 'train.log', 'w') as log:
            rc = subprocess.call(shlex.split(cmd), stdout=log, stderr=subprocess.STDOUT, env=env)
        txt = (o / 'train.log').read_text()
        oom = 'out of memory' in txt.lower()
        hist = []
        if (o / 'report.json').exists():
            hist = json.load(open(o / 'report.json'))['history']
        last = hist[-1] if hist else {}
        # the fastest logged interval: the others contain compile warmup or a data-loader epoch restart
        sps = max((h['train/steps_per_sec'] for h in hist), default=0)
        rows.append({'batch': b, 'exit': rc, 'oom': oom, 'steps_per_sec': round(sps, 3),
                     'samples_per_sec': round(b * sps, 1),
                     'peak_mem_gb': round(last.get('train/peak_mem_gb', 0), 2)})
        (o / 'checkpoint.pt').unlink(missing_ok=True)
        print(f"  {row['run_id']} batch {b}: {rows[-1]}", flush=True)
        if rc != 0:
            break
    with open(d / 'bsweep.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    ok = [r for r in rows if r['exit'] == 0]
    best = max(ok, key=lambda r: r['samples_per_sec']) if ok else {}
    return {'max_batch': ok[-1]['batch'] if ok else 0, 'max_batch_mem_gb': ok[-1]['peak_mem_gb'] if ok else None,
            'best_batch': best.get('batch'), 'best_samples_per_sec': best.get('samples_per_sec'),
            'sweep': ' '.join(f"{r['batch']}:{r['peak_mem_gb']}GB/{r['steps_per_sec']}it/s" +
                              (' OOM' if r['oom'] else '') for r in rows)}


def run_one(row, gpu, a, out):
    rid = row['run_id']
    d = out / rid
    d.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, 'PYTHONNOUSERSITE': '1', 'HF_HUB_OFFLINE': '1'}
    if gpu is not None:
        env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    gpu_name = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader', '-i', '0'], env=env,
                              capture_output=True, text=True).stdout.strip()
    train = (f'{sys.executable} -m gaussgen.generative_prior.scripts.train_cardiac {smoke_args(row["args"], a)} '
             f'--out {d} --steps {a.steps} ' + SMOKE.format(limit=a.limit, batch=a.batch, probe=a.steps // 2,
                                                             steps=a.steps))
    res = {'run_id': rid, 'gpu': gpu if gpu is not None else os.environ.get('SLURMD_NODENAME', ''),
           'gpu_name': gpu_name, 'train_cmd': train}
    if a.sweep_only:
        res.update(batch_sweep(row, env, a, d))
        (d / 'result.json').write_text(json.dumps(res, indent=2))
        print(f"[gpu {gpu}] {rid}: sweep {res['sweep']}", flush=True)
        return res
    t0 = time.time()
    with open(d / 'train.log', 'w') as log:
        rc = subprocess.call(shlex.split(train), stdout=log, stderr=subprocess.STDOUT, env=env)
    txt = (d / 'train.log').read_text()
    res.update(train_exit=rc, train_min=round((time.time() - t0) / 60, 1),
               steps_per_sec=last(r'step\s+\d+\s+train/l_fm.*?train/steps_per_sec ([\d.e+-]+)', txt),
               final_l_fm=last(r'train/l_fm ([\d.]+)', txt), val_l_fm=last(r'val/l_fm ([\d.]+)', txt),
               train_peak_mem_gb=last(r'train/peak_mem_gb ([\d.]+)', txt),
               probe_val_psnr_holdout=last(r'val/psnr_holdout (nan|[\d.]+)', txt),
               )
    if rc == 0:
        t1 = time.time()
        ev = (f'{sys.executable} scripts/eval/heldout_world.py --runs {d} --subjects {a.eval_subjects} '
              f'--steps 25 --wandb disabled --out {d / "heldout"}')
        with open(d / 'eval.log', 'w') as log:
            rc2 = subprocess.call(shlex.split(ev), stdout=log, stderr=subprocess.STDOUT, env=env)
            if rc2 == 0:
                rc2 = subprocess.call(shlex.split(f'{sys.executable} scripts/eval/heldout_world.py --summarize '
                                                  f'{d / "heldout"}'), stdout=log, stderr=subprocess.STDOUT,
                                      env=env)
        res.update(eval_exit=rc2, eval_min=round((time.time() - t1) / 60, 1))
        sj = d / 'heldout' / 'summary.json'
        if rc2 == 0 and sj.exists():
            s = json.load(open(sj))
            for m in ('linear', rid, 'target_fit'):        # heldout_world summary.json: <method>/<metric>
                v = s.get(f'{m}/psnr_holdout')
                if v is not None:
                    res[f'holdout_{"model" if m == rid else "ceiling" if m == "target_fit" else m}_psnr'] = round(v, 2)
    else:
        res['error'] = next((l for l in reversed(txt.splitlines()) if 'Error' in l), '')[:200]
    if a.sweep:
        res.update(batch_sweep(row, env, a, d))
    (d / 'result.json').write_text(json.dumps(res, indent=2))
    print(f"[gpu {gpu}] {rid}: train exit {res['train_exit']} ({res['train_min']} min, "
          f"{res.get('steps_per_sec')} it/s), eval exit {res.get('eval_exit')}", flush=True)
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--csv', default='configs/experiment_runs.csv')
    p.add_argument('--out', default='runs/smoke_plan')
    p.add_argument('--gpus', nargs='+', default=['0'])
    p.add_argument('--only', nargs='*', default=None)
    p.add_argument('--steps', type=int, default=1000)
    p.add_argument('--limit', type=int, default=300, help='subjects per split (--world-limit)')
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--eval-subjects', type=int, default=5)
    p.add_argument('--sweep', type=int, nargs='*', default=[8, 16, 32, 64, 128],
                   help='batch sizes of the speed/memory sweep, tried in order until OOM; none = skip')
    p.add_argument('--sweep-steps', type=int, default=40)
    p.add_argument('--sweep-only', action='store_true', help='only the batch-size sweep (no training / evaluation)')
    p.add_argument('--task', type=int, default=None, help='run only row TASK of the csv on the visible GPU (Slurm)')
    p.add_argument('--collect', action='store_true', help='merge <out>/*/result.json into <out>/results.csv')
    a = p.parse_args()
    rows = list(csv.DictReader(open(a.csv)))
    out = Path(a.out)
    if a.collect:
        order = [r['run_id'] for r in rows]
        res = [json.load(open(f)) for f in out.glob('*/result.json') if f.parent.name in order]
        write(res, out, order)
        print(f'{len(res)}/{len(rows)} runs -> {out / "results.csv"}')
        return
    if a.task is not None:
        out.mkdir(parents=True, exist_ok=True)
        run_one(rows[a.task], None, a, out)
        return
    if a.only:
        rows = [r for r in rows if r['run_id'] in a.only]
    out.mkdir(parents=True, exist_ok=True)
    queue, results, lock = list(rows), [], threading.Lock()

    def worker(gpu):
        while True:
            with lock:
                if not queue:
                    return
                row = queue.pop(0)
            r = run_one(row, gpu, a, out)
            with lock:
                results.append(r)
                write(results, out, [x['run_id'] for x in rows])

    threads = [threading.Thread(target=worker, args=(g,)) for g in a.gpus]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f'done: {sum(r["train_exit"] == 0 and r.get("eval_exit") == 0 for r in results)}/{len(results)} '
          f'runs passed -> {out / "results.csv"}')


def write(results, out, order):
    results = sorted(results, key=lambda r: order.index(r['run_id']))
    cols = list(dict.fromkeys(k for r in results for k in r if k != 'train_cmd')) + ['train_cmd']
    with open(out / 'results.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(results)


if __name__ == '__main__':
    main()
