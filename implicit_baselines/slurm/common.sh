# Sourced by the implicit_baselines SLURM scripts (submit them from the repository root). Sets up the Python
# environment, the results root and the cohort's data directory, and checks the environment before anything trains.
# Every setting below can be overridden from the environment of the submitting shell (sbatch exports it), e.g.
#     CONDA_ENV=other_env UKBB_OUT_ROOT=/path/to/results sbatch implicit_baselines/slurm/metalearn.sh 1k
# The default environment is the repository's conda env `gaussprior` (python 3.11, torch 2.11 + CUDA 12.8): build it
# with the commands at the top of configs/requirements_gaussprior.txt (exact versions: requirements_gaussprior.lock.txt).
#
# Cohorts (the --cohort argument of every script): the training lists of three preprocessed directories, nested
# (the 100 are in the 1k, the 1k in the 10k), with the same 100 validation and 100 test subjects in all three:
#     100   sa_la_lowmotion400/train_subjects.txt     (100 subjects)
#     1k    sa_la_lowmotion1400/train_subjects.txt    (1000)
#     10k   sa_la_lowmotion/train_subjects.txt        (10000)

: "${CONDA_SH:=$HOME/miniconda3/etc/profile.d/conda.sh}"
: "${CONDA_ENV:=gaussprior}"                   # conda env of this repo: configs/requirements_gaussprior.txt
: "${UKBB_OUT_ROOT:=$HOME/results/GS_prior}"     # runs: $UKBB_OUT_ROOT/<baseline>/compr_<c>/<run>, job logs: slurm_logs/
: "${PREP_ROOT:=/path/to/worldspace_preprocess}"
export UKBB_OUT_ROOT PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1

REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO_DIR" || { echo "Error: repository directory $REPO_DIR not found"; exit 1; }
[ -d implicit_baselines/shared ] || { echo "Error: no implicit_baselines/ in $REPO_DIR (submit from the repository root)"; exit 1; }

source "$CONDA_SH" || { echo "Error: cannot source $CONDA_SH"; exit 1; }
conda activate "$CONDA_ENV" || { echo "Error: no conda environment $CONDA_ENV"; exit 1; }
if [ "${CONDA_DEFAULT_ENV:-}" != "$CONDA_ENV" ] || [[ "$(command -v python)" != "${CONDA_PREFIX:-?}/bin/python" ]]; then
    echo "Error: conda environment $CONDA_ENV is not active (python: $(command -v python))"; exit 1
fi
echo "conda env $CONDA_ENV: $(command -v python) on $(hostname)"
WORKERS="${SLURM_CPUS_PER_TASK:-8}"

# cohort_setup <100|1k|10k>: DATA_DIR and N_TRAIN of the cohort, and the epoch schedule of the multi-subject
# pipelines scaled to the same number of optimisation steps in every cohort (that of 1100 epochs of the 1k cohort):
# EPOCHS, LAST_SAVE_EPOCH (checkpoints 2, 4, ..., LAST_SAVE_EPOCH), EVAL_EVERY and RESUME_EVERY epochs.
cohort_setup() {
    case "$1" in
        100) DATA_DIR="$PREP_ROOT/sa_la_lowmotion400";  N_TRAIN=100
             EPOCHS=11000; LAST_SAVE_EPOCH=8192; EVAL_EVERY=100; RESUME_EVERY=100 ;;
        1k)  DATA_DIR="$PREP_ROOT/sa_la_lowmotion1400"; N_TRAIN=1000
             EPOCHS=1100;  LAST_SAVE_EPOCH=1024; EVAL_EVERY=10;  RESUME_EVERY=10 ;;
        10k) DATA_DIR="$PREP_ROOT/sa_la_lowmotion";     N_TRAIN=10000
             EPOCHS=110;   LAST_SAVE_EPOCH=64;   EVAL_EVERY=1;   RESUME_EVERY=1 ;;
        *)   echo "Error: cohort '$1': choose 100, 1k or 10k"; exit 2 ;;
    esac
    for s in train val test; do
        [ -f "$DATA_DIR/${s}_subjects.txt" ] || { echo "Error: $DATA_DIR/${s}_subjects.txt missing"; exit 1; }
    done
}

# arg_value FLAG DEFAULT ARGS...: the last value given for FLAG (as "FLAG v" or "FLAG=v") in ARGS, else DEFAULT.
arg_value() {
    local flag="$1" val="$2"
    shift 2
    while [ $# -gt 0 ]; do
        case "$1" in
            "$flag") [ $# -gt 1 ] && val="$2"; shift ;;
            "$flag"=*) val="${1#*=}" ;;
        esac
        shift
    done
    echo "$val"
}

# size_tag ARGS...: the network size for the run name: w<width> with --width, else c<C> with --compr-label C (the
# nominal compression that also names the compr_<C> folder, e.g. --params 2560 --compr-label 3 -> c3), else p<N> with
# --params N (a parameter budget given directly, e.g. p2560 for 256 Gaussians x 10), else c<100 x --param-fraction>
# (c10 by default), so runs of different sizes get different names (a run name must be unique across the compr_*
# folders).
size_tag() {
    local w c p pf
    w=$(arg_value --width "" "$@")
    if [ -n "$w" ]; then echo "w$w"; return; fi
    c=$(arg_value --compr-label "" "$@")
    if [ -n "$c" ]; then awk -v c="$c" 'BEGIN { printf "c%g", c }'; return; fi
    p=$(arg_value --params "" "$@")
    if [ -n "$p" ]; then echo "p$p"; return; fi
    pf=$(arg_value --param-fraction 0.1 "$@")
    awk -v f="$pf" 'BEGIN { printf "c%g", 100 * f }'
}

# holdout_tag ARGS...: the hold-out protocol of --holdout (alias --holdout-every; cardiac_eval/holdout.py) for the run
# name, in its canonical spelling: ho-none (default), ho-every<K> (K alone means every<K>), ho-stride<K>, ho-keep<N>.
# Runs with different hold-outs get different names; the same protocol spelt differently gets the same one.
holdout_tag() {
    local h=none
    while [ $# -gt 0 ]; do                              # the last --holdout / --holdout-every (one option in train.py)
        case "$1" in
            --holdout|--holdout-every) [ $# -gt 1 ] && h="$2"; shift ;;
            --holdout=*|--holdout-every=*) h="${1#*=}" ;;
        esac
        shift
    done
    h=$(echo "$h" | tr '[:upper:]' '[:lower:]')
    [[ "$h" =~ ^[0-9]+$ ]] && h="every$h"
    [[ "$h" == "every0" || "$h" == "stride1" ]] && h="none"
    if ! [[ "$h" =~ ^(none|every[1-9][0-9]*|stride[1-9][0-9]*|keep[1-9][0-9]*)$ ]]; then
        echo "Error: --holdout '$h': none, every<K> / K, stride<K> or keep<N>" >&2
        return 2
    fi
    echo "ho-$h"
}

# preflight ARGS...: the GPU, the Python packages and the network weights of the metrics (cardiac_eval: LPIPS's
# AlexNet, the FID / KID extractors of --fid-extractors), before training starts.
preflight() {
    local metrics frames extractors
    metrics=$(arg_value --metrics "psnr,ssim,lpips,fid,kid" "$@")
    frames=$(arg_value --frames "ed" "$@")
    extractors=$(arg_value --fid-extractors "inception-v3-compat" "$@")
    WANDB_ARG=$(arg_value --wandb "online" "$@") METRICS="$metrics" FRAMES="$frames" EXTRACTORS="$extractors" \
        python - <<'EOF' || exit 1
import importlib.util, os, sys
from pathlib import Path
need = ["torch", "nibabel", "numpy", "pandas", "matplotlib", "PIL"]
want = {m.strip() for m in os.environ["METRICS"].split(",")}
fid, lp = bool({"fid", "kid"} & want), "lpips" in want
extractors = [e.strip() for e in os.environ["EXTRACTORS"].split(",") if e.strip()] if fid else []
if fid:
    need.append("torch_fidelity")
if lp:
    need.append("lpips")
missing = [m for m in need if importlib.util.find_spec(m) is None]
if missing:
    sys.exit(f"Error: {', '.join(missing)} missing in this environment (pip install torch-fidelity lpips; the "
             "medical extractors: torch-fidelity-med), or leave the metric out of --metrics")
if fid:
    sys.path.insert(0, os.getcwd())
    from cardiac_eval.metrics import available_extractors
    unknown = [e for e in extractors if e not in available_extractors()]
    if unknown:
        sys.exit(f"Error: feature extractor(s) {', '.join(unknown)} not registered with the installed torch_fidelity "
                 "(the medical ones need torch-fidelity-med: pip install "
                 "git+https://github.com/niklasbubeck/torch-fidelity-med einops monai-generative gdown)")
import torch
if not torch.cuda.is_available():
    sys.exit("Error: no CUDA device visible")
print(f"python {sys.version.split()[0]}, torch {torch.__version__}, {torch.cuda.get_device_name(0)}")
if os.environ["FRAMES"] != "ed" and importlib.util.find_spec("imageio_ffmpeg") is None:
    print("Warning: imageio-ffmpeg missing: cine videos (.mp4) will fail; pip install imageio-ffmpeg")
cached = {"inception-v3-compat": "weights-inception-2015-12-05-6726825d.pth",
          "radimagenet-resnet50": "RadImageNet-ResNet50_notop.pth", "lpips": "alexnet-owt-7be5be79.pth"}
for name in extractors + (["lpips"] if lp else []):
    w = Path(torch.hub.get_dir()) / "checkpoints" / cached.get(name, "")
    if name not in cached or not w.exists():
        print(f"Warning: the weights of {name} may not be cached ({w if name in cached else torch.hub.get_dir()}); "
              "they are downloaded on first use, which fails on a node without internet access (load them once "
              "from a login node)")
mode = os.environ["WANDB_ARG"]
if mode != "disabled":                       # W&B never stops a run, but say why nothing gets logged
    spec = importlib.util.find_spec("wandb")
    if spec is None or not spec.origin:      # not installed (a stray wandb/ run folder imports as a namespace)
        print("Warning: wandb is not installed in this environment: W&B logging is off (pip install wandb, then "
              "wandb login on a login node)")
    elif mode == "online":
        sys.path.insert(0, os.getcwd())
        from implicit_baselines.shared.wandb_utils import api_key_available
        if not api_key_available():
            print("Warning: no W&B login for this wandb version's server (run wandb login on a login node): W&B "
                  "logging is off")
EOF
}

# run_python SCRIPT ARGS...: the training command, printed, then run with srun.
run_python() {
    echo "+ python -u $*"
    srun python -u "$@"
}

# cohort_figures RUN: after a fine-tuning task, redraw the cohort-vs-single-subject figures of the cohort run RUN
# (<root>/<approach>/compr_<C>/<run>, or <root>/<approach>/<run> looked up in compr_*/) and the overviews of its
# protocols: scripts/analysis/plot_cohort_vs_single.py --runs RUN, against the fine-tuning step and time, log and
# linear x -> <root>/figures/cohort_vs_single/. Every task redraws (the last one with all results); CPU only, a few
# minutes. FIGURE_ARGS (default --no-fid: the per-subject FIDs take long) replaces the extra arguments;
# COHORT_FIGURES=0 skips it. Never fails the job.
cohort_figures() {
    [ "${COHORT_FIGURES:-1}" = 1 ] || return 0
    local run="$1"
    [ -d "$run" ] || run=$(ls -d "$(dirname "$run")"/compr_*/"$(basename "$run")" 2>/dev/null | head -n 1)
    if [ -z "$run" ] || [ ! -d "$run" ]; then
        echo "cohort figures: run $1 not found"; return 0
    fi
    # shellcheck disable=SC2086
    echo "+ python scripts/analysis/plot_cohort_vs_single.py --runs $run ${FIGURE_ARGS---no-fid}"
    # shellcheck disable=SC2086
    python scripts/analysis/plot_cohort_vs_single.py --runs "$run" ${FIGURE_ARGS---no-fid} ||
        echo "Warning: cohort figures not drawn (exit $?)"
    return 0
}
