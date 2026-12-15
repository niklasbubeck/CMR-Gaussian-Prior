#!/usr/bin/bash
#SBATCH -J GT_REEVAL
#SBATCH --output=slurm_logs/%x_%A_%a.out
#SBATCH --partition=universe,asteroids
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00

# Recompute the training-set metrics of a Gaussian dataset whose meta.json still has the former K-nearest ones
# (scripts/data/build_gaussian_dataset.py reeval: every Gaussian splatted onto each slice from gaussians.npz; the
# former values kept under metrics_knn; subjects already marked metrics.renderer = splat are skipped, so it can run
# while the dataset is still being built and be resubmitted). The array tasks split the subjects (--shard i/n).
# Submit from the repository root:
#   sbatch --array=0-1 gaussgen/gaussian_splatting_chol/slurm/train_set_reeval.sbatch <dataset dir>
set -uo pipefail
OUT=${1:?usage: train_set_reeval.sbatch <dataset dir>}
source "${SLURM_SUBMIT_DIR:-$PWD}/implicit_baselines/slurm/common.sh"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
I=${SLURM_ARRAY_TASK_ID:-0}; N=${SLURM_ARRAY_TASK_COUNT:-1}
echo "reeval $OUT shard $I/$N on $(hostname)"
python -u scripts/data/build_gaussian_dataset.py reeval --out "$OUT" --shard "$I/$N"
