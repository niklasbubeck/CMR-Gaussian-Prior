#!/bin/bash
# Partition, QoS and GPU type are cluster-specific: adapt the #SBATCH lines. Set --time explicitly: a cluster's
# default wall time silently caps a run.
#SBATCH --job-name=gaussgen
#SBATCH --gres=gpu:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=14-00:00:00
#SBATCH --open-mode=append
#SBATCH --output=runs/logs/%x-%j.out
#SBATCH --error=runs/logs/%x-%j.err
#
# Training on the full split (DDP). The recipe is train_cardiac.py's defaults (v-prediction, logit-normal t, EMA,
# 32 registers, compile, patchify, warm-up); this file sets the data, the model size and the job's own flags.
# One job per run; resubmitting continues from runs/<RUN>/checkpoint.pt (--resume auto).
#     RUN=d_rope GPUS=1 BATCH=11 ARGS="--rope" sbatch --gres=gpu:1 slurm/train.sbatch
#     RUN=h2_photometric_render BATCH=11 ARGS="--rope --guidance photometric --render-loss" sbatch slurm/train.sbatch
# Targets: the fits evaluated at frame 0 on the fly + frame-0 SAX images, both phase-tagged (the dataset refuses
# a mismatched pair).
set -uo pipefail
source slurm/env.sh
RUN=${RUN:?set RUN}; GPUS=${GPUS:-2}; BATCH=${BATCH:?set BATCH (per GPU)}; STEPS=${STEPS:-2_000_000}
NVIEWS=${NVIEWS:-8}; PHASE_FRAME=${PHASE_FRAME:-0}
HIDDEN_DIM=${HIDDEN_DIM:-768}; N_BLOCKS=${N_BLOCKS:-12}; N_HEADS=${N_HEADS:-12}   # ~140M
WORKERS=${WORKERS:-12}; MAX_CACHE=${MAX_CACHE:-64}; WGROUP=${WGROUP:-ablation}; ARGS=${ARGS:-}
# Probe suite: SSIM / LPIPS + 2D / 3D PSNR, LAX planes, 10-sample uncertainty map, 25 Euler steps.
EVAL_ARGS=${EVAL_ARGS---image-metrics --lax-probe --uncertainty-samples 10 --probe-steps 25}
OUT=runs/$RUN; mkdir -p "$OUT"
echo "run $RUN  job ${SLURM_JOB_ID:-} on $(hostname)  $(date)  batch $BATCH x $GPUS  steps $STEPS  args ${ARGS:-<defaults>}"
$PY -m torch.distributed.run --standalone --nproc_per_node="$GPUS" -m gaussgen.generative_prior.scripts.train_cardiac \
    --lmdb "$L/sparse_gauss_bf16.lmdb" --phase-frame "$PHASE_FRAME" \
    --ed-lmdb "$L/ukbb_sax_f${PHASE_FRAME}_fp16.lmdb" \
    --mri-root "$UKBB" --splits-json "$D/lrz_splits.json" --valid-ids "$D/tum_valid_ids.txt" \
    --stats-cache "$D/tum_stats_f${PHASE_FRAME}.npz" --frames-root "$FRAMES" \
    --out "$OUT" --steps "$STEPS" --batch-size "$BATCH" --n-views "$NVIEWS" \
    --hidden-dim "$HIDDEN_DIM" --blocks "$N_BLOCKS" --heads "$N_HEADS" \
    --resume auto --ckpt-every 2000 --log-every 10 --eval-subjects 16 \
    --sample-subjects 4 --timelapse-frames 0 --no-feature-cache \
    --num-workers "$WORKERS" --max-cache-subjects "$MAX_CACHE" \
    --wandb-name "$RUN" --wandb-group "$WGROUP" $EVAL_ARGS $ARGS
STATUS=$?; echo "[$(date)] $RUN exited with status $STATUS"; exit $STATUS
