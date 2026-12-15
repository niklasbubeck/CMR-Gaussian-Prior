#!/usr/bin/bash

#SBATCH -J GP_train     # Job name (submit with -J GP_<run> to tell the runs apart in squeue)
#SBATCH --output=slurm_logs/%x_%j.out   # Standard output of the script (the folder must exist)
#SBATCH --mem=96G
#SBATCH --partition=universe
#SBATCH --gres=gpu:a40:1     # the baselines' GPU type (A40, 46 GB), for comparable timings
#SBATCH --cpus-per-task=16   # data-loader workers (SAX stacks + fits are read per subject)
#SBATCH --time=4-00:00:00    # resubmitting the same command resumes from <run>/checkpoint.pt

# Train the generative prior (gaussgen/generative_prior/scripts/train_cardiac.py) on the world-space data of a cohort,
# on one A40. Submit from the repository root:
#   sbatch -J GP_<tag> gaussgen/generative_prior/slurm/train_world.sh <cohort> <K> <tag> [extra train_cardiac arguments]
#     <cohort>  100 | 1k | 10k: train_subjects.txt of sa_la_lowmotion400 / sa_la_lowmotion1400 / sa_la_lowmotion
#     <K>       256 | 1024 | 4096: the training-set fits <compression_results>/train_set/gauss_<METHOD>_k<K>
#               (METHOD=pou by default, additive for the plain-sum fits)
#     <tag>     the run's name part (letters, digits, '.', '_', '-'), e.g. base or sxyz0.33
# e.g. the prior-noise comparison of 2026-11-21:
#   sbatch -J GP_k1024_base   gaussgen/generative_prior/slurm/train_world.sh 1k 1024 base
#   sbatch -J GP_k1024_s0.33  gaussgen/generative_prior/slurm/train_world.sh 1k 1024 sxyz0.33 --noise-scale-xyz 0.33
# Run: $UKBB_OUT_ROOT/generative_prior/gauss_<METHOD>_k<K>/<cohort>_<tag> (checkpoint.pt, best.pt, figures/,
# hardware.json, log); W&B project GaussPriors, group generative_prior/gauss_<METHOD>_k<K>/<cohort>_<tag>.
#
# The recipe (train_cardiac's defaults + the h2 blocks of configs/experiment_runs.csv): model B (768 / 12 / 12),
# v-prediction, logit-normal t, EMA, RoPE, photometric gradient channels, render loss R_Seen + R_Held through the PSF,
# the fits' own forward model (splat), compile. Effective batch 64 = BATCH 8 x ACCUM 8 (e1 / H2: 32 x 2 GPUs,
# 16 x accum 4 on an A100). Open-ended: STEPS large and a constant lr, so runs are compared at equal steps; stop or
# let the 4-day limit end a segment, resubmit to continue.
# Validation (as the implicit baselines): every PROBE_EVERY steps a short probe of the first VAL_SUBJECTS (8) val
# subjects (EMA, 25 Euler steps, fixed seed; every other SAX slice held out; PSNR / SSIM of the kept, held-out and
# long-axis planes against the images; best.pt by val/psnr_holdout) and of PROBE_SUBJECTS (32) training subjects, with
# the centre-movement figures; log_probe.csv + figures/probe_curves.png in the run folder. The val subjects' fits (for
# val/l_fm and the target-fit reference) are the single-subject val fits of the same recipe and K (VAL_GAUSSIANS,
# default <compression_results>/single_subject/gauss_<METHOD>/compr_<3|12|50>/val_ho-none for K 256 / 1024 / 4096);
# without them val is scored on the images only. checkpoints/step_<2^n>.pt (from 1024) keep the history for the
# evaluation of the whole val split afterwards (scripts/eval/heldout_world.py --runs <run>/checkpoints/step_*.pt
# --split val --subjects 100 --fits-root <VAL_GAUSSIANS>).
# Data: the training subjects are preloaded into RAM and, after 20 steps, into VRAM as far as they fit next to
# the measured training peak (train_cardiac --data-cache auto); file reads are retried; a failed launch restarts.
# Environment overrides: BATCH, ACCUM, STEPS, PROBE_EVERY, PROBE_SUBJECTS, VAL_SUBJECTS, VAL_GAUSSIANS, METHOD,
# COMPRESSION_ROOT, MAX_RESTARTS (3), RESTART_WAIT (120 s); extra arguments are passed last, so they override everything here.

COHORT="$1"; K="$2"; TAG="$3"
if [ -z "$COHORT" ] || [ -z "$K" ] || [ -z "$TAG" ] || [[ "$TAG" == -* ]]; then
    echo "Usage: sbatch gaussgen/generative_prior/slurm/train_world.sh <100|1k|10k> <K> <tag> [extra arguments]"
    exit 2
fi
shift 3
[[ "$TAG" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "Error: tag '$TAG': letters, digits, '.', '_', '-' only"; exit 2; }

source "${SLURM_SUBMIT_DIR:-$PWD}/implicit_baselines/slurm/common.sh"
cohort_setup "$COHORT"
: "${METHOD:=pou}"
: "${COMPRESSION_ROOT:=/path/to/compression_results}"
GAUSS_ROOT="$COMPRESSION_ROOT/train_set/gauss_${METHOD}_k${K}"
[ -f "$GAUSS_ROOT/config.json" ] || { echo "Error: no Gaussian dataset at $GAUSS_ROOT"; exit 1; }
DSET_DIR="$UKBB_OUT_ROOT/generative_prior/gauss_${METHOD}_k${K}"
OUT="$DSET_DIR/${COHORT}_${TAG}"
mkdir -p "$OUT"
BATCH="${BATCH:-8}"; ACCUM="${ACCUM:-8}"; STEPS="${STEPS:-5_000_000}"
PROBE_EVERY="${PROBE_EVERY:-10000}"; PROBE_SUBJECTS="${PROBE_SUBJECTS:-32}"; VAL_SUBJECTS="${VAL_SUBJECTS:-8}"
case "$K" in 256) C=3 ;; 1024) C=12 ;; 4096) C=50 ;; *) C="" ;; esac     # the single-subject fits with K Gaussians
VAL_GAUSSIANS="${VAL_GAUSSIANS:-${C:+$COMPRESSION_ROOT/single_subject/gauss_${METHOD}/compr_${C}/val_ho-none}}"
VAL_ARGS=()
if [ -n "$VAL_GAUSSIANS" ] && [ -d "$VAL_GAUSSIANS" ]; then
    VAL_ARGS=(--val-gaussians "$VAL_GAUSSIANS")
else
    echo "Warning: no val fits (${VAL_GAUSSIANS:-none for K $K}): val is scored on the images only"
fi
NW=$(( WORKERS > 2 ? WORKERS - 2 : 1 ))
echo "Generative prior: cohort $COHORT ($N_TRAIN subjects, $DATA_DIR), fits $GAUSS_ROOT"
echo "  run $OUT; batch $BATCH x accum $ACCUM, steps $STEPS, $NW loader workers; extra: $*"
echo "  val: $VAL_SUBJECTS subjects every $PROBE_EVERY steps, fits ${VAL_GAUSSIANS:-none}"
preflight --metrics psnr,ssim "$@"

# Automatic restart: a failed launch (e.g. a transient I/O error of the shared filesystem) is retried up to
# MAX_RESTARTS times after RESTART_WAIT seconds; --resume auto continues from $OUT/checkpoint.pt (at most
# --ckpt-every steps are repeated). A finished run (exit 0) ends the loop.
: "${MAX_RESTARTS:=3}"; : "${RESTART_WAIT:=120}"
attempt=0
while true; do
    run_python -m gaussgen.generative_prior.scripts.train_cardiac \
        --world-gaussians "$GAUSS_ROOT" --world-images "$DATA_DIR" \
        --stats-cache "$DSET_DIR/stats_${COHORT}.npz" \
        --out "$OUT" --resume auto \
        --rope --guidance photometric --render-loss \
        --batch-size "$BATCH" --grad-accum "$ACCUM" --steps "$STEPS" \
        --num-workers "$NW" --max-cache-subjects 128 \
        --ckpt-every 2000 --log-every 50 --val-every 2000 \
        --probe-every "$PROBE_EVERY" --probe-splits train,val --probe-subjects "$PROBE_SUBJECTS" --probe-steps 25 \
        --val-subjects "$VAL_SUBJECTS" "${VAL_ARGS[@]}" \
        --sample-every 0 --no-final-eval --timelapse-frames 0 \
        --wandb online \
        "$@"
    rc=$?
    [ "$rc" -eq 0 ] && break
    attempt=$((attempt + 1))
    if [ "$attempt" -gt "$MAX_RESTARTS" ]; then
        echo "train_world: training exited with code $rc, $MAX_RESTARTS restarts used up: giving up ($(date))"
        exit "$rc"
    fi
    echo "train_world: training exited with code $rc ($(date)); restart $attempt / $MAX_RESTARTS in" "${RESTART_WAIT} s, resuming from $OUT/checkpoint.pt"
    sleep "$RESTART_WAIT"
done
