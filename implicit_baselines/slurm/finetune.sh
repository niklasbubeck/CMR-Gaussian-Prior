#!/usr/bin/bash

#SBATCH -J INR_FT        # Job name
#SBATCH --output=slurm_logs/%x_%j.out   # Standard output of the script (the folder must exist)
#SBATCH --mem=48G
#SBATCH --partition=universe
#SBATCH --gres=gpu:a40:1     # every baseline on the same GPU type (A40, 46 GB), for comparable timings
#SBATCH --cpus-per-task=8
#SBATCH --time=2-00:00:00    # finished checkpoints are skipped, so resubmitting continues

# Fit the validation (default) or test subjects to every checkpoint of a metalearn run (feat_grid_cohort: finetune_single.sh)
# (implicit_baselines/<pipeline>/finetune.py) and evaluate them: the multi-subject counterpart of single_subject.sh.
# Submit from the repository root:
#   sbatch implicit_baselines/slurm/finetune.sh metalearn <training run> [extra finetune.py arguments]
#     <training run>  its name (as metalearn.sh prints it, e.g. 1k_c10; found under any compr_*
#                     folder of $UKBB_OUT_ROOT/<pipeline>) or its path
# e.g.
#   sbatch implicit_baselines/slurm/finetune.sh metalearn 1k_c10
#   sbatch implicit_baselines/slurm/finetune.sh metalearn 1k_c10 --split test --ckpts last
#   sbatch -J INR_FT_s3 implicit_baselines/slurm/finetune.sh metalearn 1k_c10 --holdout stride3   # fit 1 slice in 3
# while training (polls for new checkpoints until the run is DONE): add --watch, or submit after it with
#   sbatch --dependency=afterok:<training job id> implicit_baselines/slurm/finetune.sh metalearn 1k_c10
# Output: <training run>/finetune_<split>_s0_n100_ho-<holdout>/ (--holdout: ho-none by default, ho-every2, ho-stride3,
# ...; cardiac_eval/holdout.py), so each hold-out gets its own folder. metalearn fine-tunes with the single-subject
# recipe's optimiser and schedule (implicit_baselines/shared/recipe.py). Extra arguments come last and override the
# defaults.

PIPELINE="$1"
RUN="$2"
if [[ "$PIPELINE" != "metalearn" ]] || [ -z "$RUN" ] || [[ "$RUN" == -* ]]; then
    echo "Usage: sbatch implicit_baselines/slurm/finetune.sh metalearn <training run name or path> [extra finetune.py arguments]"
    exit 2
fi
shift 2

source "${SLURM_SUBMIT_DIR:-$PWD}/implicit_baselines/slurm/common.sh"
[ -d "$RUN" ] || RUN="$UKBB_OUT_ROOT/$PIPELINE/$RUN"     # a name: looked up under $UKBB_OUT_ROOT/<pipeline>/compr_*/
echo "Fine-tuning $PIPELINE run $RUN"
echo "Additional arguments passed: $*"
preflight "$@"

run_python "implicit_baselines/$PIPELINE/finetune.py" \
    --train-run "$RUN" \
    --workers "$WORKERS" \
    "$@"
RC=$?
cohort_figures "$RUN"     # the run's cohort-vs-single figures (step / time, log / linear x), CPU only
exit $RC
