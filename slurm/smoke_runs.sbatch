#!/bin/bash
#SBATCH --job-name=smoke-plan
#SBATCH --partition=universe
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=runs/logs/%x-%A_%a.out
#
# Smoke test of the experiment plan (scripts/experiments/smoke_runs.py): array task i runs row i of
# configs/experiment_runs.csv (1k steps + keep-k eval + batch-size sweep) on one A40. Submit from the repo root:
#     sbatch --array=0-17 slurm/smoke_runs.sbatch
#     python scripts/experiments/smoke_runs.py --collect      # afterwards: runs/smoke_plan/results.csv
# Settings (env): EXTRA (more smoke_runs.py arguments, e.g. "--steps 200 --sweep").
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
ENV=${GAUSSGEN_ENV:-/path/to/envs/gaussgen}
export PATH=$ENV/bin:$PATH                        # the env's openssl first: the system one breaks the inductor
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1
echo "task ${SLURM_ARRAY_TASK_ID} on $(hostname): $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
python -u scripts/experiments/smoke_runs.py --task "${SLURM_ARRAY_TASK_ID}" ${EXTRA:-}
