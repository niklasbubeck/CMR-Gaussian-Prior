#!/usr/bin/bash

#SBATCH -J INR_FTS
#SBATCH --output=slurm_logs/%x_%A_%a.out
#SBATCH --mem=24G
#SBATCH --partition=universe
#SBATCH --gres=gpu:a40:1         # the A40 like every training / single-subject fit: comparable fit times
#SBATCH --exclude=deinosuchus     # its NFS mounts failed jobs (2026-11-15)
#SBATCH --cpus-per-task=8
#SBATCH --time=1-00:00:00

# Fine-tune a metalearn run's checkpoints on the val / test subjects with exactly the single-subject SIREN loop
# (feat_grid_cohort runs: a grid optimised through the checkpoint's frozen decoder in the same
# loop, implicit_baselines/feat_grid_cohort/finetune_single.py; detected from the run's config.json)
# (implicit_baselines/single_subject/train.py --init-checkpoint <checkpoint>): the same per-subject trainer, data,
# PSF, evaluation and outputs as the compression study's SIREN baseline, only starting from the meta-learned weights
# (the recipe's schedule unless lr options are passed). An array job, one task per (hold-out, checkpoint, shard); the
# shards of a (hold-out, checkpoint) share one run folder (--shard, --resume):
#   <training run>/finetune_single/compr_<C>/<split>_ho-<holdout>_<s<SSSSSSS> | ep<EEEEE>>/<subject>/ (log_eval.csv,
#   features_final.pt, ...)  (--out-root <dir> as an extra argument: <dir>/compr_<C>/... instead)
# Checkpoints: s<outer step> -> checkpoints/step_<step>.pt (meta_train.py --save-steps, the default since 2026-11-17),
# a number -> checkpoints/epoch_<epoch>.pt (epoch checkpoints, e.g. the 2026-11 test run 1k_c12).
# Submit from the repository root:
#   sbatch --array=0-<H x E x S - 1>[%<parallel>] implicit_baselines/slurm/finetune_single.sh <training run dir> \
#          <hold-outs, comma-separated> <checkpoints, comma-separated> <shards> [extra train.py arguments]
#   task t: hold-out number t / (E x S), checkpoint number (t / S) % E, shard t % S
# e.g. the 100 val subjects, no hold-out, 5 step checkpoints, 1 shard (5 tasks), 10k steps x 8192 points with the
# SIREN recipe's schedule:
#   sbatch --array=0-4 implicit_baselines/slurm/finetune_single.sh <run dir> none s0,s250,s1000,s4000,s16000 1 \
#          --split val --steps 10000 --points 8192 --video-subjects 0 --save-nifti false --pooled-fid false \
#          --wandb disabled

RUN="$1"; HOLDOUTS="$2"; CKPT_EPOCHS="$3"; S="$4"   # not EPOCHS: common.sh sets that
if [ $# -lt 4 ] || [ ! -f "$RUN/config.json" ]; then
    echo "Usage: sbatch --array=... implicit_baselines/slurm/finetune_single.sh <training run dir> <hold-outs> <epochs> <shards> [train.py args]"
    exit 2
fi
shift 4
source "${SLURM_SUBMIT_DIR:-$PWD}/implicit_baselines/slurm/common.sh"
cohort_setup 100                              # DATA_DIR with the 100 val / test subjects (the same in every cohort)
IFS=, read -ra HO <<< "$HOLDOUTS"
IFS=, read -ra EP <<< "$CKPT_EPOCHS"
E=${#EP[@]}
T=${SLURM_ARRAY_TASK_ID:-0}
if [ "$T" -ge $(( ${#HO[@]} * E * S )) ]; then
    echo "array task $T: only ${#HO[@]} hold-outs x $E checkpoints x $S shards"; exit 0
fi
H="${HO[$(( T / (E * S) ))]}"
TOKEN="${EP[$(( (T / S) % E ))]}"
SHARD=$(( T % S ))
if [[ "$TOKEN" == s* ]]; then                 # s<outer step>: checkpoints/step_<step>.pt (meta_train.py --save-steps)
    CKPT="$RUN/checkpoints/step_$(printf %07d "${TOKEN#s}").pt"; SUFFIX="s$(printf %07d "${TOKEN#s}")"
else                                          # an epoch: checkpoints/epoch_<epoch>.pt
    CKPT="$RUN/checkpoints/epoch_$(printf %05d "$TOKEN").pt"; SUFFIX="ep$(printf %05d "$TOKEN")"
fi
[ -f "$CKPT" ] || { echo "Error: no checkpoint $CKPT"; exit 1; }
# the training run's network size: its --params / --compr-label (else its --param-fraction)
read -r PARAMS COMPR PF AD < <(python - "$RUN/config.json" <<'EOF'
import json, sys
a = json.load(open(sys.argv[1]))
b = a.get("baseline")
kind = "feat_grid_cohort" if b == "feat_grid_cohort" else "siren"
print(a.get("params") or "-", a.get("compr_label") or "-", a.get("param_fraction") or "-", kind)
EOF
)
SIZE=()
if [ "$AD" = feat_grid_cohort ]; then  # a grid per subject through the run's frozen shared decoder
    SCRIPT=implicit_baselines/feat_grid_cohort/finetune_single.py
    INIT=(--decoder-checkpoint "$CKPT")
else                            # metalearn: the single-subject SIREN started from the checkpoint's network
    SCRIPT=implicit_baselines/single_subject/train.py
    INIT=(--init-checkpoint "$CKPT")
    [ "$PARAMS" != "-" ] && SIZE+=(--params "$PARAMS") || SIZE+=(--param-fraction "$PF")
fi
[ "$COMPR" != "-" ] && SIZE+=(--compr-label "$COMPR")
SPLIT=$(arg_value --split val "$@")
NAME="${SPLIT}_ho-${H}_${SUFFIX}"
echo "Fine-tuning $CKPT with the single-subject loop: $SPLIT subjects of $DATA_DIR, hold-out $H, shard $SHARD of $S -> $RUN/finetune_single/.../$NAME (task $T)"
echo "Additional arguments passed: $*"
preflight "$@"
run_python "$SCRIPT" \
    --data-dir "$DATA_DIR" \
    "${INIT[@]}" \
    "${SIZE[@]}" \
    --holdout "$H" \
    --out-root "$RUN/finetune_single" \
    --run-name "$NAME" \
    --resume \
    --shard "$SHARD" "$S" \
    --workers "$WORKERS" \
    "$@"
RC=$?
cohort_figures "$RUN"     # the run's cohort-vs-single figures (step / time, log / linear x), CPU only
exit $RC
