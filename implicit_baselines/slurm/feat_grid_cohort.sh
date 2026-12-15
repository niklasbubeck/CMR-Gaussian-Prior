#!/usr/bin/bash

#SBATCH -J INR_FGC      # Job name
#SBATCH --output=slurm_logs/%x_%j.out   # Standard output of the script (the folder must exist)
#SBATCH --mem=64G
#SBATCH --partition=universe
#SBATCH --gres=gpu:a40:1     # every baseline on the same GPU type (A40, 46 GB), for comparable timings
#SBATCH --cpus-per-task=16   # threads for loading the cohort
#SBATCH --time=4-00:00:00    # resubmitting the same command resumes from last.pt

# Train the cohort feature-grid model (implicit_baselines/feat_grid_cohort/train.py, Neural Volumes-style): one multi-level
# dense feature grid per subject, one MLP decoder shared by all. Submit from the repository root:
#   sbatch implicit_baselines/slurm/feat_grid_cohort.sh <cohort> [<tag>] [extra train.py arguments]
#     <cohort>  100 | 1k | 10k: train_subjects.txt of sa_la_lowmotion400 / sa_la_lowmotion1400 / sa_la_lowmotion
#     <tag>     optional name part (letters, digits, '.', '_', '-'), e.g. f8
# e.g.
#   sbatch implicit_baselines/slurm/feat_grid_cohort.sh 1k --params 10240 --compr-label 12
#   sbatch -J INR_FGC_f4 implicit_baselines/slurm/feat_grid_cohort.sh 1k f4 --params 10240 --compr-label 12 --grid-features 4
# Run: $UKBB_OUT_ROOT/feat_grid_cohort/compr_<c>/<cohort>_<size>[_<tag>] (the compression study passes --out-root
# <compression_results>/feat_grid_cohort: scripts/experiments/submit_feat_grid_cohort_study.sh). --params N is the budget of ONE
# subject's grid (the shared decoder is not counted). Everything else is train.py's defaults: the tuned recipe, 4
# subjects x 8192 voxels x 16 PSF samples per step, 524288 (2^19) steps for every cohort, checkpoints/step_<s>.pt at 0
# and every power of two, whole-subject evaluations every 10k steps, last.pt about every 2k steps. The run name is
# fixed and --resume is set, so resubmitting the same command continues it. Extra arguments are passed to train.py
# (e.g. --max-steps). Afterwards, fit a grid per val / test subject through the frozen decoder of each checkpoint:
# implicit_baselines/slurm/finetune_single.sh.

COHORT="$1"
if [ -z "$COHORT" ] || [[ "$COHORT" == -* ]]; then
    echo "Usage: sbatch implicit_baselines/slurm/feat_grid_cohort.sh <100|1k|10k> [<tag>] [extra train.py arguments]"
    exit 2
fi
shift
TAG=""
if [ $# -gt 0 ] && [[ "$1" != -* ]]; then TAG="$1"; shift; fi
[[ -z "$TAG" || "$TAG" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "Error: tag '$TAG': letters, digits, '.', '_', '-' only"; exit 2; }

source "${SLURM_SUBMIT_DIR:-$PWD}/implicit_baselines/slurm/common.sh"
cohort_setup "$COHORT"
RUN_NAME="${COHORT}_$(size_tag "$@")${TAG:+_$TAG}"
echo "Cohort feature-grid training: cohort $COHORT ($N_TRAIN subjects, $DATA_DIR), run $RUN_NAME"
echo "Additional arguments passed: $*"
preflight "$@"

run_python implicit_baselines/feat_grid_cohort/train.py \
    --data-dir "$DATA_DIR" \
    --run-name "$RUN_NAME" \
    --resume \
    --workers "$WORKERS" \
    "$@"
