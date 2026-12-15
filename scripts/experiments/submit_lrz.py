"""Submit the rows of configs/experiment_runs.csv to the LRZ AI systems: per run a chain of --segments 2-day jobs
(slurm/lrz_train.sbatch, 2 H100s each), every segment resuming the previous one (afterany dependency). The runs
alternate between the partitions (lrz-hgx-h100-94x4, mcml-hgx-h100-94x4 with QoS mcml) so both queues are used.
Submit from the repository root on the LRZ login node:

    python scripts/experiments/submit_lrz.py --dry-run                 # print the sbatch commands
    python scripts/experiments/submit_lrz.py --only e1 e1_L            # some runs
    python scripts/experiments/submit_lrz.py --kind core               # the core runs only
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
from pathlib import Path

PARTITIONS = [('lrz-hgx-h100-94x4', None), ('mcml-hgx-h100-94x4', 'mcml')]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--csv', default='configs/experiment_runs.csv')
    p.add_argument('--only', nargs='*', default=None, help='run ids (default: every row)')
    p.add_argument('--kind', default=None, help='only rows of this kind (core / optional)')
    p.add_argument('--segments', type=int, default=3, help='2-day jobs per run')
    p.add_argument('--group', default='lrz', help='W&B group')
    p.add_argument('--after', default=None,
                   help='job id the first segment of every run waits for (afterany), e.g. the last segment of the '
                        'run a --fork-from row branches off')
    p.add_argument('--gpus', type=int, default=2,
                   help='GPUs per job (a full node: 4); the CSV batch_per_gpu applies per GPU, so keep the effective '
                        'batch with the row. CPUs and memory scale with it (16 CPUs x 4 GB per GPU)')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    rows = list(csv.DictReader(open(a.csv)))
    if a.only:
        rows = [r for r in rows if r['run_id'] in a.only]
    if a.kind:
        rows = [r for r in rows if r['kind'] == a.kind]
    Path('runs/logs').mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(rows):
        part, qos = PARTITIONS[i % len(PARTITIONS)]
        env = {**os.environ, 'RUN': r['run_id'], 'STEPS': r['steps'], 'BATCH': r['batch_per_gpu'],
               'ACCUM': r['grad_accum'], 'ARGS': r['args'], 'GROUP': a.group, 'GPUS': str(a.gpus)}
        prev, ids = a.after, []
        for s in range(a.segments):
            cmd = ['sbatch', '--parsable', f'--job-name={r["run_id"]}', f'--partition={part}']
            if a.gpus != 2:
                cmd += [f'--gres=gpu:{a.gpus}', f'--cpus-per-task={16 * a.gpus}']
            if qos:
                cmd.append(f'--qos={qos}')
            if prev:
                cmd.append(f'--dependency=afterany:{prev}')
            cmd.append('slurm/lrz_train.sbatch')
            if a.dry_run:
                print(f"RUN={r['run_id']} BATCH={r['batch_per_gpu']} ACCUM={r['grad_accum']} ARGS='{r['args']}' "
                      + ' '.join(cmd))
                prev = f'<{r["run_id"]}-{s}>'
                continue
            prev = subprocess.run(cmd, env=env, check=True, capture_output=True, text=True).stdout.strip().split(';')[0]
            ids.append(prev)
        if not a.dry_run:
            print(f"{r['run_id']:9s} {part:20s} jobs {' -> '.join(ids)}")


if __name__ == '__main__':
    main()
