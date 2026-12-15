#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:2
#SBATCH --mem-per-cpu=4G
#SBATCH --time=2-00:00:00
#SBATCH --open-mode=append
#SBATCH --output=runs/logs/%x-%j.out
#
# One 2-day segment of a row of configs/experiment_runs.csv on 2 H100s of the LRZ AI systems (DDP). Submitted by
# scripts/experiments/submit_lrz.py, which sets the partition / QoS and chains the segments of a run; every segment
# continues from runs/lrz/<RUN>/checkpoint.pt and the same W&B run (--resume auto).
# Settings (env): RUN, STEPS, BATCH (per GPU), ACCUM, ARGS (the row's flags, last: they override the ones here),
# GROUP (W&B group), GPUS (default 2; with a matching --gres).
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source ~/miniconda3/bin/activate
conda activate "${GAUSSGEN_CONDA_ENV:-gaussgen}"
export PYTHONNOUSERSITE=1
RUN=${RUN:?set RUN}; STEPS=${STEPS:?set STEPS}; BATCH=${BATCH:?set BATCH (per GPU)}; ACCUM=${ACCUM:-1}
ARGS=${ARGS:-}; GROUP=${GROUP:-lrz}; GPUS=${GPUS:-2}
OUT=runs/lrz/$RUN; mkdir -p "$OUT"
echo "run $RUN  job ${SLURM_JOB_ID:-} ($SLURM_JOB_PARTITION) on $(hostname)  $(date)"
echo "  $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1) x $GPUS  batch $BATCH x $GPUS x accum $ACCUM"
echo "  args ${ARGS:-<defaults>}"
python -m torch.distributed.run --standalone --nproc_per_node=$GPUS -m gaussgen.generative_prior.scripts.train_cardiac \
    --out "$OUT" --steps "$STEPS" --batch-size "$BATCH" --grad-accum "$ACCUM" --resume auto --ckpt-every 2000 \
    --sample-every 0 --no-final-eval --wandb-name "$RUN" --wandb-group "$GROUP" $ARGS
STATUS=$?; echo "[$(date)] $RUN exited with status $STATUS"; exit $STATUS
