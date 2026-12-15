#!/bin/bash
#SBATCH --job-name=gauss-ds
#SBATCH --partition=asteroids
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=24:00:00
#SBATCH --nice=100
#SBATCH --open-mode=append
#SBATCH --output=runs/logs/%x-%A_%a.out
#
# Gaussian dataset (scripts/data/build_gaussian_dataset.py) on Slurm: every task takes one GPU and runs WORKERS
# workers on it, all sharing the dataset's claim queue with any other workers (e.g. local GPUs). The array index means
# nothing: a task claims subjects until its time budget, so an array larger than the free GPUs is a pool that keeps
# filling them as they free up. Submit from the repository root:
#     OUT=data/worldspace_preprocess/mean_psf_gaussians_k1024 sbatch --array=0-15 slurm/build_gaussian_dataset.sbatch
# Settings (env): OUT (required), K (1024), STEPS (10000), WORKERS per GPU (2), EXTRA (more builder arguments).
# Stop: touch $OUT/_control/DRAIN (workers finish their subject). Progress: build_gaussian_dataset.py summarize.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
ENV=${GAUSSGEN_ENV:-/path/to/envs/gaussgen}
export PATH=$ENV/bin:$PATH                        # the env's openssl first: the system one breaks the inductor
export PYTHONNOUSERSITE=1
OUT=${OUT:?set OUT}; K=${K:-1024}; STEPS=${STEPS:-10000}; WORKERS=${WORKERS:-2}
TAG="slurm-${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}"
echo "$TAG on $(hostname): $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
ls "$OUT/config.json" >/dev/null 2>&1 || ls "$(dirname "$OUT")" >/dev/null || { echo "cannot see $OUT"; exit 2; }
# claim nothing new 15 min before the time limit (one 10k-step fit is ~2-4 min)
END=$(squeue -h -j "$SLURM_JOB_ID" -o %L 2>/dev/null | head -1)
BUDGET=$(python - "$END" <<'EOF'
import sys
s = sys.argv[1].strip() or '24:00:00'
d, _, t = s.rpartition('-')
h, m, sec = ([0, 0] + [int(x) for x in t.split(':')])[-3:]
print(max(600, (int(d or 0) * 86400 + h * 3600 + m * 60 + sec) - 900))
EOF
)
mkdir -p "$OUT/_control/logs"
for w in $(seq 1 "$WORKERS"); do
    python -u scripts/data/build_gaussian_dataset.py run --out "$OUT" --K "$K" --steps "$STEPS" \
        --worker-id "$TAG-w$w" --time-budget "$BUDGET" ${EXTRA:-} \
        >> "$OUT/_control/logs/$TAG-w$w.log" 2>&1 &
    sleep 20                                      # stagger the first compiles
done
trap 'kill -TERM $(jobs -p) 2>/dev/null; wait' TERM USR1    # workers finish their subject, then exit
wait
echo "$TAG done"
