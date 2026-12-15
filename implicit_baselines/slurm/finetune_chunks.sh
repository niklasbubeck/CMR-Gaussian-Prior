#!/usr/bin/bash

#SBATCH -J INR_FTC
#SBATCH --output=slurm_logs/%x_%A_%a.out
#SBATCH --mem=32G
#SBATCH --partition=universe
#SBATCH --gres=gpu:a40:1         # the A40 like every training / single-subject fit: comparable fit times
#SBATCH --exclude=deinosuchus     # its NFS mounts failed jobs (2026-11-15)
#SBATCH --cpus-per-task=4
#SBATCH --time=2-00:00:00

# Fine-tune a metalearn run's checkpoints on many subjects in parallel: an array job, one
# task per (hold-out, chunk of subjects), each task one finetune.py run (subjects of the chunk batched, every selected
# checkpoint, finished checkpoints skipped on resubmission). Results: <training run>/finetune_<split>_s<start>_n<chunk>_
# ho-<holdout>/ (next to the run; scripts/analysis/plot_cohort_vs_single.py merges the chunks of a protocol).
# Submit from the repository root:
#   sbatch --array=0-<H x C - 1>[%<parallel>] implicit_baselines/slurm/finetune_chunks.sh <pipeline> <run name or path> \
#          <hold-outs, comma-separated> <subjects> <chunk size> [extra finetune.py arguments]
#   task t: hold-out number t / C, subjects (t % C) x chunk ... + chunk (C = ceil(subjects / chunk))
# e.g. the 100 val subjects in chunks of 10 for 4 hold-outs (40 tasks, at most 10 at a time):
#   sbatch --array=0-39%10 implicit_baselines/slurm/finetune_chunks.sh metalearn 1k_c12 none,stride2,stride3,stride4 \
#          100 10 --split val --steps 10000 --points-per-subject 8192 --lr 1e-4 --lr-schedule exponential \
#          --lr-min-factor 0.1 --warmup-steps 0

PIPELINE="$1"; RUN="$2"; HOLDOUTS="$3"; N="$4"; CHUNK="$5"
if [ $# -lt 5 ] || [[ "$PIPELINE" != "metalearn" ]]; then
    echo "Usage: sbatch --array=... implicit_baselines/slurm/finetune_chunks.sh metalearn <run> <hold-outs> <subjects> <chunk> [finetune.py args]"
    exit 2
fi
shift 5
source "${SLURM_SUBMIT_DIR:-$PWD}/implicit_baselines/slurm/common.sh"
[ -d "$RUN" ] || RUN="$UKBB_OUT_ROOT/$PIPELINE/$RUN"     # a name: looked up under $UKBB_OUT_ROOT/<pipeline>/compr_*/
IFS=, read -ra HO <<< "$HOLDOUTS"
NC=$(( (N + CHUNK - 1) / CHUNK ))
T=${SLURM_ARRAY_TASK_ID:-0}
if [ "$T" -ge $(( ${#HO[@]} * NC )) ]; then
    echo "array task $T: only ${#HO[@]} hold-outs x $NC chunks"; exit 0
fi
H="${HO[$(( T / NC ))]}"
START=$(( (T % NC) * CHUNK ))
NS=$(( N - START < CHUNK ? N - START : CHUNK ))
echo "Fine-tuning $PIPELINE run $RUN: hold-out $H, subjects $START .. $(( START + NS - 1 )) (task $T)"
echo "Additional arguments passed: $*"
preflight "$@"
run_python "implicit_baselines/$PIPELINE/finetune.py" \
    --train-run "$RUN" \
    --holdout "$H" \
    --start-index "$START" \
    --n-subjects "$NS" \
    --workers "$WORKERS" \
    "$@"
RC=$?
cohort_figures "$RUN"     # the run's cohort-vs-single figures (step / time, log / linear x), CPU only
exit $RC
