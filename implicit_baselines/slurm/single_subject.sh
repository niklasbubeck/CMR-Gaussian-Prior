#!/usr/bin/bash

#SBATCH -J INR_SINGLE    # Job name
#SBATCH --output=slurm_logs/%x_%j.out   # Standard output of the script (the folder must exist)
#SBATCH --mem=24G
#SBATCH --partition=universe
#SBATCH --gres=gpu:a40:1     # every baseline on the same GPU type (A40, 46 GB), for comparable timings
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00      # 100 subjects x 5k steps (the recipe) take ~3-5 h on an A40; resubmitting the same command resumes

# The single-subject baseline (implicit_baselines/single_subject/train.py): one SIREN per subject of the validation
# (default) or test list, fitted from scratch with the locked-in recipe (implicit_baselines/shared/recipe.py), and the
# cohort statistics (cohort_summary.csv, metrics.csv) over them.
# Submit from the repository root; one job, one GPU, the subjects one after another (optionally a job array splits
# them over N GPUs: --array=0-<N-1>):
#   sbatch [--array=0-<N-1>] implicit_baselines/slurm/single_subject.sh <cohort> [<tag>] [--holdout <spec>] [extra train.py arguments]
#     <cohort>  100 | 1k | 10k: sizes the network as for the multi-subject runs on that training cohort (its median
#               slice count and pixels per slice), so the widths and the step-0 network match theirs; the fitted
#               val / test subjects are the same 100 in every cohort's directory
#     <tag>     optional name part (letters, digits, '.', '_', '-')
#     --holdout SAX slices kept out of training and scored separately (*_holdout metrics, next to the linear
#               interpolation between the kept neighbours, *_holdout_linear; cardiac_eval/holdout.py), named in the
#               run folder (ho-<spec>):
#                 none       (default) every slice fitted
#                 every<K>   1 slice in every K held out (k % K == K // 2); every2 is the evaluation protocol
#                 stride<K>  1 slice in every K fitted, the other K - 1 held out; the (S - 1) % K slices of an
#                            S-slice stack that do not fill a stride step are split over both ends, the larger
#                            half at the end (stride3 of 9 slices fits 1, 4, 7; stride4 of 10 fits 0, 4, 8);
#                            stride2 holds out the same slices as every2
#                 keep<N>    N slices spread over the stack fitted, the rest held out
#               The network size does not depend on it (--param-fraction counts every slice), so the runs of
#               different hold-outs share the width, learning rate and step-0 network.
# e.g.
#   sbatch implicit_baselines/slurm/single_subject.sh 100
#   sbatch -J INR_SS_test_c50 implicit_baselines/slurm/single_subject.sh 100 --split test --param-fraction 0.5
#   sbatch --array=0-9 implicit_baselines/slurm/single_subject.sh 100      # 10 GPUs, 10 subjects each
#   for h in none stride2 stride3 stride4; do                              # fit all / 1 in 2 / 1 in 3 / 1 in 4 slices
#       sbatch -J INR_SS_$h implicit_baselines/slurm/single_subject.sh 100 --holdout $h
#   done
#   sbatch implicit_baselines/slurm/single_subject.sh 100 --params 2560 --compr-label 3 --holdout stride3
#     --params N: the parameter budget given directly instead of --param-fraction (here 256 Gaussians x 10 params);
#     --compr-label C names the run c<C> in the folder compr_<C> (-> compr_3/100_val_c3_ho-stride3); without it the
#     run is p<N> in compr_<realised % of the typical subject's voxels>
# With an array, every task fits the subjects at positions p with p % N == task (--shard) into one run folder,
# $UKBB_OUT_ROOT/single_subject/compr_<c>/<cohort>_<split>_<size>_ho-<holdout>[_<tag>] (e.g. 100_val_c10_ho-stride3);
# the statistics are rewritten whenever a subject finishes, so the last task to finish leaves them complete. 5k
# steps per subject (the recipe; --steps to change, with a lower --lr for long runs of wide networks). The run name is fixed and --resume is set: resubmitting the same command skips finished subjects
# and continues interrupted ones. Extra arguments come last and override the defaults below. Every baseline runs on an
# A40 (universe) for comparable timings.

COHORT="$1"
if [ -z "$COHORT" ] || [[ "$COHORT" == -* ]]; then
    echo "Usage: sbatch [--array=0-<N-1>] implicit_baselines/slurm/single_subject.sh <100|1k|10k> [<tag>] [--holdout none|every<K>|stride<K>|keep<N>] [extra train.py arguments]"
    exit 2
fi
shift
TAG=""
if [ $# -gt 0 ] && [[ "$1" != -* ]]; then TAG="$1"; shift; fi
[[ -z "$TAG" || "$TAG" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "Error: tag '$TAG': letters, digits, '.', '_', '-' only"; exit 2; }

source "${SLURM_SUBMIT_DIR:-$PWD}/implicit_baselines/slurm/common.sh"
cohort_setup "$COHORT"
SPLIT=$(arg_value --split val "$@")
HOLDOUT=$(holdout_tag "$@") || exit 2
RUN_NAME="${COHORT}_${SPLIT}_$(size_tag "$@")_${HOLDOUT}${TAG:+_$TAG}"
SHARD=()
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
    [ "${SLURM_ARRAY_TASK_MIN:-0}" -eq 0 ] || { echo "Error: array indices must start at 0 (--array=0-<N-1>)"; exit 2; }
    SHARD=(--shard "$SLURM_ARRAY_TASK_ID" "$((SLURM_ARRAY_TASK_MAX + 1))")
fi
echo "Single-subject cohort: $SPLIT subjects of $DATA_DIR, sized for the $COHORT cohort; run $RUN_NAME ${SHARD[*]}"
echo "Additional arguments passed: $*"
preflight "$@"

run_python implicit_baselines/single_subject/train.py \
    --data-dir "$DATA_DIR" \
    --run-name "$RUN_NAME" \
    --resume \
    --size-cohort 0 "$N_TRAIN" \
    --workers "$WORKERS" \
    "${SHARD[@]}" \
    "$@"
