#!/usr/bin/bash

#SBATCH -J GS_SINGLE
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --mem=24G
#SBATCH --partition=universe
#SBATCH --gres=gpu:a40:1     # every single-subject baseline on the same GPU type (A40), like the SIREN jobs
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00      # 100 subjects x 10k steps; resubmitting the same command resumes (finished subjects skipped)

# Single-subject Gaussian fits (gaussgen/gaussian_splatting_chol/implemented/fit.py, the slice-splatting trainer) of
# the 100 validation or test subjects, one after another, with the compression study's recipe:
#   10k steps, 8192 pixels per step (all fitted slices, SplatConfig default), exponential lr decay to 1 % (default),
#   PoU lr x1 / additive x1.5, region penalty (1, 10 mm), anisotropy cap 8, PSF on, amp off, compiled + CUDA graph.
# Submit from the repository root:
#   sbatch gaussgen/gaussian_splatting_chol/slurm/single_subject.sh <pou|additive> <3|12|50> <val|test> <none|stride2|stride3|stride4> [extra fit.py args]
# Compression C % = 256 / 1024 / 4096 Gaussians (x 10 parameters: 2560 / 10240 / 40960, the SIREN budgets).
# Output: $COMPRESSION_OUT/gauss_<method>/compr_<C>/<split>_ho-<holdout>/<subject>/ (gaussians.npz, log_eval.csv,
# log_train.csv, videos/, learning_curves.png) + the cohort statistics; W&B online (GaussPoU / GaussAdd_single_subject).
# Initialisation: from the image (default); the extra argument --init random (image-free) writes to
# gauss_<method>_randinit/ instead (W&B GaussPoU / GaussAdd_single_subject_randinit).

METHOD="$1"; COMPR="$2"; SPLIT="$3"; HOLDOUT="$4"
if [ $# -lt 4 ]; then
    echo "Usage: sbatch gaussgen/gaussian_splatting_chol/slurm/single_subject.sh <pou|additive> <3|12|50> <val|test> <none|stride2|stride3|stride4> [extra fit.py args]"
    exit 2
fi
shift 4
case "$METHOD" in pou) LR=() ;; additive) LR=(--lr-scale 1.5) ;; *) echo "Error: method $METHOD"; exit 2 ;; esac
case "$COMPR" in 3) N=256 ;; 12) N=1024 ;; 50) N=4096 ;; *) echo "Error: compression $COMPR (3|12|50)"; exit 2 ;; esac
: "${COMPRESSION_OUT:=/path/to/compression_results/single_subject}"

source "${SLURM_SUBMIT_DIR:-$PWD}/implicit_baselines/slurm/common.sh"
cohort_setup 100                         # DATA_DIR = sa_la_lowmotion400: the 100 val / 100 test subjects
INIT=$(arg_value --init image "$@")
case "$INIT" in image) DIR="gauss_$METHOD" ;; random) DIR="gauss_${METHOD}_randinit" ;; *) echo "Error: --init $INIT"; exit 2 ;; esac
echo "Gaussians ($METHOD, $N = ${COMPR} %, init $INIT): $SPLIT subjects of $DATA_DIR, hold-out $HOLDOUT -> $COMPRESSION_OUT/$DIR/compr_$COMPR/${SPLIT}_ho-$HOLDOUT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

run_python -m gaussgen.gaussian_splatting_chol.implemented.fit \
    --data-dir "$DATA_DIR" --split "$SPLIT" --num-gaussians "$N" --render "$METHOD" --trainer splat --psf on \
    --steps 10000 --holdout "$HOLDOUT" "${LR[@]}" \
    --region-reg 1 --region-margin-mm 10 --set aniso_reg=0.1 --set max_aniso=8.0 \
    --eval-every 5000 --wandb online \
    --out-root "$COMPRESSION_OUT/$DIR" --config-name "compr_$COMPR" --run-name "${SPLIT}_ho-$HOLDOUT" \
    "$@"
