#!/usr/bin/bash
#SBATCH -J GS_TRAIN
#SBATCH --output=slurm_logs/%x_%A_%a.out
#SBATCH --partition=universe,asteroids
#SBATCH --gres=gpu:1                     # any GPU: the training-set fits are not timed against other methods
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=3-00:00:00
#SBATCH --open-mode=append

# Gaussian fits of the training subjects (scripts/data/build_gaussian_dataset.py with the slice-splatting trainer) for
# the compression study: full stacks (no hold-out), 10k steps, 8192 pixels per step, exponential lr decay, region
# penalty (1, 10 mm), anisotropy cap 8, additive lr x1.5. Every array task runs FIT_WORKERS workers on its GPU; all
# workers of all tasks share the dataset's claim queue (resumable: resubmit to continue; failed subjects in
# $OUT/_control/failed). Submit from the repository root, one array per configuration:
#   sbatch --array=0-1 gaussgen/gaussian_splatting_chol/slurm/train_set.sbatch <out dir> <256|1024|4096> <mean|additive>
# (RENDER mean = partition of unity.) Progress: python scripts/data/build_gaussian_dataset.py summarize --out $OUT
set -uo pipefail
# arguments (not --export: on this cluster sbatch --export=... fails with "user env retrieval failed")
OUT=${1:-${OUT:?usage: train_set.sbatch <out> <K> <mean|additive>}}; K=${2:-${K:?}}; RENDER=${3:-${RENDER:?}}
FIT_WORKERS=${FIT_WORKERS:-2}            # fit workers per GPU (not WORKERS: common.sh sets that to the CPU count)
MAX_FITS=${MAX_FITS:-300}                # subjects per builder process before it is restarted (host-memory growth)
: "${PREP_ROOT:=/path/to/worldspace_preprocess}"
source "${SLURM_SUBMIT_DIR:-$PWD}/implicit_baselines/slurm/common.sh"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # the builder runs as a script: the repository on the path
ROOT="$PREP_ROOT/sa_la_lowmotion"
EXTRA=(--set region_reg=1.0 --set region_margin_mm=10.0 --set aniso_reg=0.1 --set max_aniso=8.0)
[ "$RENDER" = additive ] && EXTRA+=(--set lr_scale=1.5)
TAG="slurm-${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}"
echo "$TAG on $(hostname): $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader); $ROOT train -> $OUT (K $K, $RENDER)"
# claim nothing new 30 min before the time limit
# this task only (an array task's squeue -j can list several lines): the first line, else the 3-day default
LEFT=$(squeue -h -j "${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}" -o %L 2>/dev/null | head -n 1)
[ -n "$LEFT" ] || LEFT=$(squeue -h -j "$SLURM_JOB_ID" -o %L 2>/dev/null | head -n 1)
BUDGET=$(python - "$LEFT" <<'PYEOF'
import sys
s = (sys.argv[1].strip().splitlines() or ['3-00:00:00'])[0].strip() or '3-00:00:00'
d, _, t = s.rpartition('-')
h, m, sec = ([0, 0] + [int(x) for x in t.split(':')])[-3:]
print(max(600, (int(d or 0) * 86400 + h * 3600 + m * 60 + sec) - 1800))
PYEOF
)
mkdir -p "$OUT/_control/logs"
DEADLINE=$(( $(date +%s) + BUDGET ))
# One fit worker: a builder process restarted every MAX_FITS subjects (exit code 75) -- its host memory grows by
# ~6-15 MB per fit (compiled kernels of the per-subject recompiles): 32 GB, the job's limit, after ~4000 fits
# (2026-11-15, OUT_OF_MEMORY) -- each restart with the time left; a TERM / USR1 reaches the running builder, which
# finishes its subject and exits, and ends the loop.
worker() {
    local w=$1 child="" stop=0 rc left
    trap 'stop=1; [ -n "$child" ] && kill -TERM "$child" 2>/dev/null' TERM USR1
    while [ "$stop" = 0 ]; do
        left=$(( DEADLINE - $(date +%s) ))
        [ "$left" -gt 600 ] || break
        python -u scripts/data/build_gaussian_dataset.py run --root "$ROOT" --split train --out "$OUT" --K "$K" \
            --render "$RENDER" --trainer splat --steps 10000 "${EXTRA[@]}" \
            --worker-id "$TAG-w$w" --time-budget "$left" --max-fits "$MAX_FITS" &
        child=$!
        rc=0; wait "$child" || rc=$?
        while kill -0 "$child" 2>/dev/null; do          # a trapped signal interrupted wait: the subject finishes
            rc=0; wait "$child" || rc=$?
        done
        child=""
        [ "$rc" = 75 ] || break
        echo "[$TAG-w$w] restarting the builder (--max-fits $MAX_FITS)"
    done
}
for w in $(seq 1 "$FIT_WORKERS"); do
    worker "$w" >> "$OUT/_control/logs/$TAG-w$w.log" 2>&1 &
    sleep 30                                      # stagger the first compiles
done
trap 'kill -TERM $(jobs -p) 2>/dev/null; wait' TERM USR1    # workers finish their subject, then exit
wait
echo "$TAG done"
