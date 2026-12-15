#!/usr/bin/bash
# The cohort feature-grid (feat_grid_cohort, Neural Volumes-style) baseline of the compression study on the cluster (submit from the repository root):
#   train     training: [100, 1k, 10k training subjects] x [3, 12, 50 %] = 9 jobs (1 A40 each,
#             implicit_baselines/slurm/feat_grid_cohort.sh with its defaults: 524288 (2^19) steps of 4 subjects x 8192
#             voxels x 16 PSF samples, train.py's decoder / grid lrs decaying to 1 %; --params = ONE subject's grid
#             (the shared decoder not counted); checkpoints at step 0 and every power of two, 1, 2, 4, ..., 524288)
#             -> $BASE/feat_grid_cohort/compr_<C>/<cohort>_c<C>/
#   finetune  per training run: the val subjects, a grid each (from the mean training grid) optimised through the frozen decoder of each step
#             checkpoint with the single-subject loop and schedule (10k steps x 8192 points, 50-step warm-up,
#             exponential decay to 1 %, lr FT_LR: 3e-2, mean training grid start) -- one array task per (hold-out,
#             checkpoint)
#             (implicit_baselines/slurm/finetune_single.sh) -> <run>/finetune_single/compr_<C>/<split>_ho-<ho>_s<step>/
# Usage: scripts/experiments/submit_feat_grid_cohort_study.sh [train|finetune] [--dry-run]
#   finetune settings (environment of the submitting shell, NOT sbatch --export -- it fails on this cluster):
#     FT_SPLIT (val), FT_HOLDOUTS (none), FT_CKPTS (s0,s256,s1024,s4096,s16384,s65536), FT_PARALLEL (8),
#     FT_GPU (a40: finetune_single.sh's A40; any: --partition=universe,asteroids --gres=gpu:1). Runs whose checkpoints
#     are missing are skipped.
#   Fit times: the no-hold-out fine-tunes on the A40 (every checkpoint), the hold-outs on any GPU; their A40 time is
#   the run's no-hold-out A40 time at the same step (same decoder, grid size and points per step at every checkpoint
#   and hold-out: identical per-step work; scripts/analysis/plot_cohort_vs_single.py maps it). The study's commands
#   (2026-11-20):
#     FT_HOLDOUTS=none FT_CKPTS=s0,s256,s1024,s4096,s16384,s65536 $0 finetune
#     FT_HOLDOUTS=stride2,stride3,stride4 FT_CKPTS=s0,s256,s1024,s4096,s16384,s65536 FT_GPU=any $0 finetune
#   COHORTS / COMPRESSIONS (default "100 1k 10k" / "3 12 50") restrict either mode, e.g. COMPRESSIONS=12.
# Resubmitting the same command resumes: training from last.pt, fine-tuning skips finished subjects.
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
OUT="$BASE/feat_grid_cohort"
: "${COHORTS:=100 1k 10k}"
: "${COMPRESSIONS:=3 12 50}"
: "${FT_SPLIT:=val}"
: "${FT_HOLDOUTS:=none}"
: "${FT_CKPTS:=s0,s256,s1024,s4096,s16384,s65536}"
: "${FT_PARALLEL:=8}"
: "${FT_LR:=3e-2}"
: "${FT_GPU:=a40}"
case $FT_GPU in
    a40) GPU_ARGS=() ;;
    any) GPU_ARGS=(--partition=universe,asteroids --gres=gpu:1) ;;
    *) echo "Error: FT_GPU=$FT_GPU (a40 or any)"; exit 2 ;;
esac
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
            submit sbatch -J "INR_FGC_${cohort}_c${C}" --time="$TIME" --exclude=deinosuchus \
                implicit_baselines/slurm/feat_grid_cohort.sh "$cohort" --params "$P" --compr-label "$C" \
                --out-root "$OUT"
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
            submit sbatch -J "INR_FGCFT_${cohort}_c${C}" --array="0-$(( N - 1 ))%${FT_PARALLEL}" "${GPU_ARGS[@]}" \
                implicit_baselines/slurm/finetune_single.sh "$RUN" "$FT_HOLDOUTS" "$FT_CKPTS" 1 \
                --split "$FT_SPLIT" --steps 10000 --points 8192 --lr "$FT_LR" --lr-schedule exponential \
                --lr-min-factor 0.01 --warmup-steps 50 --video-subjects 0 --save-nifti false --pooled-fid false \
                --wandb disabled
        fi
    done
done
