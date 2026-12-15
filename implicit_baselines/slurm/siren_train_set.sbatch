#!/usr/bin/bash
#SBATCH -J SR_TRAIN
#SBATCH --output=slurm_logs/%x_%A_%a.out
#SBATCH --partition=universe,asteroids
#SBATCH --gres=gpu:1                     # any GPU: the training-set fits are not timed against other methods
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=3-00:00:00
#SBATCH --open-mode=append

# SIREN fits of the training subjects (scripts/data/build_siren_dataset.py) for the compression study, the counterpart
# of the Gaussian training set (gaussgen/gaussian_splatting_chol/slurm/train_set.sbatch): one SIREN per subject with
# the single-subject recipe of the val / test runs (10k steps, 8192 voxels x 16 PSF samples, lr 1e-3, 50-step
# warm-up, exponential decay to 1e-5, no hold-out); final weights (siren.pt) and final metrics (meta.json) only.
# Every array task runs FIT_WORKERS workers on its GPU; all workers of all tasks share the dataset's claim queue
# (resumable: resubmit to continue; failed subjects in $OUT/_control/failed). Submit from the repository root, one
# array per size:
#   sbatch --array=0-9 implicit_baselines/slurm/siren_train_set.sbatch <out dir> <width> <compression label> [<ids file>]
#     width 24 / 49 / 100 = 3 / 12 / 50 % (2569 / 10144 / 41101 parameters, as the val / test SIRENs)
#     ids file: only these training subjects (e.g. the 1k cohort, sa_la_lowmotion1400/train_subjects.txt); default all
# Progress: python scripts/data/build_siren_dataset.py summarize --out <out dir>
set -uo pipefail
# arguments (not --export: on this cluster sbatch --export=... fails with "user env retrieval failed")
OUT=${1:?usage: siren_train_set.sbatch <out> <width> <compr label> [<ids file>]}; WIDTH=${2:?}; COMPR=${3:?}
IDS=${4:-}
SUBSET=(); [ -n "$IDS" ] && SUBSET=(--subjects-file "$IDS")
FIT_WORKERS=${FIT_WORKERS:-1}            # fit workers per GPU (not WORKERS: common.sh sets that to the CPU count)
MAX_FITS=${MAX_FITS:-500}                # subjects per builder process before it is restarted (host-memory growth)
: "${PREP_ROOT:=/path/to/worldspace_preprocess}"
source "${SLURM_SUBMIT_DIR:-$PWD}/implicit_baselines/slurm/common.sh"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # the builder runs as a script: the repository on the path
ROOT="$PREP_ROOT/sa_la_lowmotion"
TAG="slurm-${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}"
echo "$TAG on $(hostname): $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader); $ROOT train${IDS:+ (only $IDS)} -> $OUT (width $WIDTH, $COMPR %)"
# claim nothing new 30 min before the time limit (this task's time left, else the 3-day default)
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
# One fit worker: a builder process restarted every MAX_FITS subjects (exit code 75), each restart with the time left;
# a TERM / USR1 reaches the running builder, which finishes its subject and exits, and ends the loop.
worker() {
    local w=$1 child="" stop=0 rc left
    trap 'stop=1; [ -n "$child" ] && kill -TERM "$child" 2>/dev/null' TERM USR1
    while [ "$stop" = 0 ]; do
        left=$(( DEADLINE - $(date +%s) ))
        [ "$left" -gt 600 ] || break
        python -u scripts/data/build_siren_dataset.py run --root "$ROOT" --split train --out "$OUT" \
            --width "$WIDTH" --compr-label "$COMPR" --steps 10000 "${SUBSET[@]}" \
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
