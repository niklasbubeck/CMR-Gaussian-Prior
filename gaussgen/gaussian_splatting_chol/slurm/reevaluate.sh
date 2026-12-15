#!/usr/bin/bash

#SBATCH -J GS_REEVAL
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --mem=24G
#SBATCH --partition=universe,asteroids
#SBATCH --gres=gpu:1             # evaluation only: any GPU
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00

# Re-evaluate finished fit.py runs from their saved Gaussians (<subject>/gaussians.npz) with the current evaluation
# renderer (implemented/reevaluate.py: every Gaussian splatted onto each plane) -- no refitting; the final-step row of
# each subject's log_eval.csv, features_final.pt and the cohort statistics are rewritten, the former ones kept as
# *_knn256. Resumable (subjects with reeval.json are skipped). Submit from the repository root:
#   sbatch gaussgen/gaussian_splatting_chol/slurm/reevaluate.sh RUN_DIR [RUN_DIR ...] [reevaluate.py options]
# e.g. the 8 runs (val / test x hold-outs) of one method and compression:
#   sbatch -J GR_pou_c12 gaussgen/gaussian_splatting_chol/slurm/reevaluate.sh $COMPRESSION_OUT/gauss_pou/compr_12/*/
if [ $# -lt 1 ]; then
    echo "Usage: sbatch gaussgen/gaussian_splatting_chol/slurm/reevaluate.sh RUN_DIR [RUN_DIR ...]"
    exit 2
fi
source "${SLURM_SUBMIT_DIR:-$PWD}/implicit_baselines/slurm/common.sh"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
echo "re-evaluating $# run(s) on $(hostname): $(nvidia-smi --query-gpu=name --format=csv,noheader)"
run_python -m gaussgen.gaussian_splatting_chol.implemented.reevaluate "$@"
