# Sourced by every slurm script. Submit from the repository root; locations come from configs/paths.env.
cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [ ! -f configs/paths.env ]; then echo "configs/paths.env missing: copy configs/paths.env.example and fill it in"; exit 2; fi
source configs/paths.env
PY=${PYTHON:-python}
L=${GAUSSGEN_LMDB_ROOT:?}; UKBB=${GAUSSGEN_UKBB_ROOT:?}; D=${GAUSSGEN_DATA_ROOT:-data}
FRAMES=${GAUSSGEN_FRAMES_ROOT:-$D/frg_frames}
export PYTHONNOUSERSITE=1                       # no per-user site packages shadowing the environment
mkdir -p runs/logs
# refuse to start on a node that cannot read the data (fails fast instead of failing every subject)
for d in "$UKBB" "$L"; do ls "$d" >/dev/null 2>&1 || { echo "PREFLIGHT FAILED on $(hostname): cannot read $d"; exit 2; }; done
