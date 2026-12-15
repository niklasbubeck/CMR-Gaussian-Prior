#!/usr/bin/bash

#SBATCH -J INR_META      # Job name
#SBATCH --output=slurm_logs/%x_%j.out   # Standard output of the script (the folder must exist)
#SBATCH --mem=64G
#SBATCH --partition=universe
#SBATCH --gres=gpu:a40:1     # every baseline on the same GPU type (A40, 46 GB), for comparable timings
#SBATCH --cpus-per-task=16   # threads for loading the cohort
#SBATCH --time=4-00:00:00    # resubmitting the same command resumes from last.pt

# Meta-train a SIREN initialisation with Reptile (implicit_baselines/metalearn/meta_train.py) on a training cohort.
# Submit from the repository root:
#   sbatch implicit_baselines/slurm/metalearn.sh <cohort> [<tag>] [extra meta_train.py arguments]
#     <cohort>  100 | 1k | 10k: train_subjects.txt of sa_la_lowmotion400 / sa_la_lowmotion1400 / sa_la_lowmotion
#     <tag>     optional name part (letters, digits, '.', '_', '-'), e.g. k128
# e.g.
#   sbatch implicit_baselines/slurm/metalearn.sh 1k
#   sbatch implicit_baselines/slurm/metalearn.sh 1k --param-fraction 0.5
#   sbatch -J INR_META_k128 implicit_baselines/slurm/metalearn.sh 10k k128 --inner-steps 128
# Run: $UKBB_OUT_ROOT/metalearn/compr_<c>/<cohort>_<size>[_<tag>] (size: c<100 x param fraction> or w<width>; the
# compression study passes --out-root <compression_results>/metalearn: scripts/experiments/submit_metalearn_study.sh).
# Defaults (2026-11-17; meta_train.py / reptile.py): every outer step runs K = 128 inner steps -- the first 128 steps
# of the single-subject SIREN fine-tuning: Adam, 50-step warm-up to 1e-3, exponential decay towards 1e-5 over 10k
# steps, 8192 voxels x 16 PSF samples -- on 4 subjects; the outer Adam lr decays exponentially 1e-4 -> 1e-6 over
# MAX_STEPS (16000) outer steps, the same for every cohort (the epochs follow from it), with theta saved at the outer
# steps SAVE_STEPS (0, 250, 500, 1k, 2k, 4k, 8k, 16k: checkpoints/step_<step>.pt, also within an epoch). Monitoring:
# 4 val subjects (theta and the K inner steps) every EVAL_EVERY epochs (common.sh). The run name is fixed and --resume
# is set, so resubmitting the same command continues it from last.pt (written at epoch ends). Extra arguments come
# last and override the defaults below. Afterwards, fine-tune the val / test subjects from the checkpoints with the
# single-subject loop: implicit_baselines/slurm/finetune_single.sh (one task per hold-out x checkpoint x shard).

COHORT="$1"
if [ -z "$COHORT" ] || [[ "$COHORT" == -* ]]; then
    echo "Usage: sbatch implicit_baselines/slurm/metalearn.sh <100|1k|10k> [<tag>] [extra meta_train.py arguments]"
    exit 2
fi
shift
TAG=""
if [ $# -gt 0 ] && [[ "$1" != -* ]]; then TAG="$1"; shift; fi
[[ -z "$TAG" || "$TAG" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "Error: tag '$TAG': letters, digits, '.', '_', '-' only"; exit 2; }

source "${SLURM_SUBMIT_DIR:-$PWD}/implicit_baselines/slurm/common.sh"
cohort_setup "$COHORT"
RUN_NAME="${COHORT}_$(size_tag "$@")${TAG:+_$TAG}"
echo "Reptile meta-training: cohort $COHORT ($N_TRAIN subjects, $DATA_DIR), run $RUN_NAME"
echo "Additional arguments passed: $*"
preflight "$@"

# Monitoring (MONITOR=1 in the submitting shell's environment; epoch checkpoints only, i.e. runs without
# --save-steps, and the batched -- ~5x slower -- metalearn/finetune.py): alongside the training, on the same GPU, the
# first MONITOR_N (4) val subjects are fine-tuned from every new checkpoint (finetune.py --watch) with MONITOR_ARGS
# (default: the SIREN single-subject schedule) into <run>/finetune_val_s0_n<MONITOR_N>_ho-none/; it ends after the
# run's DONE marker. For step checkpoints use implicit_baselines/slurm/finetune_single.sh after the training.
MONITOR_PID=""
if [ "${MONITOR:-0}" = 1 ]; then
    : "${MONITOR_N:=4}"
    : "${MONITOR_ARGS:=--steps 10000 --points-per-subject 8192 --lr 1e-3 --lr-schedule exponential --lr-min-factor 0.01 --warmup-steps 50}"
    (
        # the run folder and checkpoints/ exist before config.json is written: wait for both it and the first checkpoint
        until ls "$UKBB_OUT_ROOT"/metalearn/compr_*/"$RUN_NAME"/config.json >/dev/null 2>&1 &&
              ls "$UKBB_OUT_ROOT"/metalearn/compr_*/"$RUN_NAME"/checkpoints/epoch_*.pt >/dev/null 2>&1; do sleep 60; done
        RUN_DIR=$(ls -d "$UKBB_OUT_ROOT"/metalearn/compr_*/"$RUN_NAME" | head -n 1)
        echo "monitor: fine-tuning $MONITOR_N val subjects from each checkpoint of $RUN_DIR ($MONITOR_ARGS)"
        # shellcheck disable=SC2086
        python -u implicit_baselines/metalearn/finetune.py --train-run "$RUN_DIR" --watch --split val \
            --start-index 0 --n-subjects "$MONITOR_N" --workers 4 $MONITOR_ARGS > "$RUN_DIR/monitor.log" 2>&1
        echo "monitor finished (exit $?)"
    ) &
    MONITOR_PID=$!
fi

# the length in outer steps (the same for every cohort) and the epochs it takes at --subjects-per-batch
: "${MAX_STEPS:=16000}"
: "${SAVE_STEPS:=0,250,500,1000,2000,4000,8000,16000}"
B=$(arg_value --subjects-per-batch 4 "$@")
STEPS_PER_EPOCH=$(( (N_TRAIN + B - 1) / B ))
N_EPOCHS=$(( (MAX_STEPS + STEPS_PER_EPOCH - 1) / STEPS_PER_EPOCH ))
echo "$MAX_STEPS outer steps = $N_EPOCHS epochs of $STEPS_PER_EPOCH; checkpoint steps $SAVE_STEPS"

run_python implicit_baselines/metalearn/meta_train.py \
    --data-dir "$DATA_DIR" \
    --run-name "$RUN_NAME" \
    --resume \
    --max-steps "$MAX_STEPS" \
    --save-steps "$SAVE_STEPS" \
    --epochs "$N_EPOCHS" \
    --first-save-epoch 1 \
    --last-save-epoch 1 \
    --eval-every "$EVAL_EVERY" \
    --resume-every "$RESUME_EVERY" \
    --val-n-subjects 4 \
    --workers "$WORKERS" \
    "$@"
RC=$?
[ -n "$MONITOR_PID" ] && wait "$MONITOR_PID"     # the monitor ends once it has fitted the last checkpoint
exit $RC
