#!/usr/bin/bash
# The meta-learning (Reptile SIREN) baseline of the compression study on the cluster (submit from the repository root):
#   train     meta-training: [100, 1k, 10k training subjects] x [3, 12, 50 %] = 9 jobs (1 A40 each,
#             implicit_baselines/slurm/metalearn.sh with its defaults: 16k outer steps of 4 subjects x the first 128
#             steps of the single-subject SIREN schedule, outer Adam 1e-4 -> 1e-6, theta saved at the outer steps
#             0, 250, 500, 1k, 2k, 4k, 8k, 16k) -> $BASE/metalearn/compr_<C>/<cohort>_c<C>/
#   finetune  per finished training run: the val subjects fine-tuned from each step checkpoint with the single-subject
#             SIREN loop and its exact schedule (10k steps x 8192 points, lr 1e-3, 50-step warm-up, exponential decay
#             to 1e-5) -- one array task per (hold-out, checkpoint) (implicit_baselines/slurm/finetune_single.sh)
#             -> <run>/finetune_single/compr_<C>/<split>_ho-<holdout>_s<step>/<subject>/
# Usage: scripts/experiments/submit_metalearn_study.sh [train|finetune] [--dry-run]
#   finetune settings (environment of the submitting shell, NOT sbatch --export -- it fails on this cluster):
#     FT_SPLIT (val), FT_HOLDOUTS (none; e.g. none,stride2,stride3,stride4), FT_CKPTS (s0,s250,...,s16000),
#     FT_PARALLEL (8: array tasks at a time). Runs whose checkpoints are missing are skipped.
#   COHORTS / COMPRESSIONS (default "100 1k 10k" / "3 12 50") restrict either mode, e.g. COMPRESSIONS=12.
# Resubmitting the same command resumes: training from last.pt (epoch ends), fine-tuning skips finished subjects.
set -u
WHAT=""; DRY=0
for a in "$@"; do
    case "$a" in
        --dry-run) DRY=1 ;;
        train|finetune) WHAT="$a" ;;
        *) echo "Usage: $0 [train|finetune] [--dry-run]"; exit 2 ;;
    esac
done
[ -n "$WHAT" ] || { echo "Usage: $0 [train|finetune] [--dry-run]"; exit 2; }
BASE=/path/to/compression_results
OUT="$BASE/metalearn"
: "${COHORTS:=100 1k 10k}"
: "${COMPRESSIONS:=3 12 50}"
: "${FT_SPLIT:=val}"
: "${FT_HOLDOUTS:=none}"
: "${FT_CKPTS:=s0,s250,s500,s1000,s2000,s4000,s8000,s16000}"
: "${FT_PARALLEL:=8}"
[ -d implicit_baselines ] || { echo "Error: run from the repository root"; exit 1; }
mkdir -p ~/results/GS_prior/slurm_logs

submit() {                                        # submit (or, with --dry-run, only print) one sbatch command
    echo "+ $*"
    [ "$DRY" = 1 ] || "$@"
}

for C in $COMPRESSIONS; do
    case $C in
        3) P=2560; TIME=3-00:00:00 ;;
        12) P=10240; TIME=4-00:00:00 ;;
        50) P=40960; TIME=7-00:00:00 ;;
        *) echo "Error: compression $C (3, 12 or 50)"; exit 2 ;;
    esac
    for cohort in $COHORTS; do
        if [ "$WHAT" = train ]; then
            submit sbatch -J "INR_META_${cohort}_c${C}" --time="$TIME" --exclude=deinosuchus \
                implicit_baselines/slurm/metalearn.sh "$cohort" --params "$P" --compr-label "$C" --out-root "$OUT"
        else
            RUN="$OUT/compr_${C}/${cohort}_c${C}"
            IFS=, read -ra CK <<< "$FT_CKPTS"
            IFS=, read -ra HO <<< "$FT_HOLDOUTS"
            missing=()
            for c in "${CK[@]}"; do
                [ -f "$RUN/checkpoints/step_$(printf %07d "${c#s}").pt" ] || missing+=("$c")
            done
            if [ ! -f "$RUN/config.json" ] || [ ${#missing[@]} -gt 0 ]; then
                echo "skip $RUN: no config.json or checkpoints missing (${missing[*]:-})"; continue
            fi
            N=$(( ${#HO[@]} * ${#CK[@]} ))
            # any GPU (overrides finetune_single.sh's A40): the fine-tune is the single-subject SIREN step for step, so
            # its A40 time is the SIREN rerun's at the same step (mapped in the figures), not measured here
            submit sbatch -J "INR_FTS_${cohort}_c${C}" --array="0-$(( N - 1 ))%${FT_PARALLEL}" \
                --partition=universe,asteroids --gres=gpu:1 \
                implicit_baselines/slurm/finetune_single.sh "$RUN" "$FT_HOLDOUTS" "$FT_CKPTS" 1 \
                --split "$FT_SPLIT" --steps 10000 --points 8192 --lr 1e-3 --lr-schedule exponential \
                --lr-min-factor 0.01 --warmup-steps 50 --video-subjects 0 --save-nifti false --pooled-fid false \
                --wandb disabled
        fi
    done
done
