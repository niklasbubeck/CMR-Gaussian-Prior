#!/usr/bin/bash
# The compression study on the cluster (submit from the repository root):
#   single-subject fits of the 100 val + 100 test subjects: [3, 12, 50 %] x [none, stride2, stride3, stride4] x
#   [Gaussians PoU, Gaussians additive, SIREN] x [val, test] = 72 jobs (1 A40 each), 10k steps x 8192 points,
#   exponential lr decay (the default), SIREN lr = the recipe's 1e-3 at every size;
#   training-set Gaussians (sa_la_lowmotion/train_subjects.txt, 10000 subjects, no hold-out): [PoU, additive] x
#   [256, 1024, 4096] = 6 array jobs of TRAIN_TASKS GPUs each (3 days).
# Usage: scripts/experiments/submit_compression_study.sh [singles|siren|gauss|randinit|train|siren_train|all] [--dry-run]
#   singles = siren + gauss (the 72 val/test jobs). randinit (not part of all): the 48 Gaussian val/test jobs again
#   with the image-free initialisation (fit.py --init random) -> $SINGLE_OUT/gauss_<method>_randinit/; RANDINIT_SPLITS
#   / RANDINIT_HOLDOUTS (default "val test" / "none stride2 stride3 stride4") restrict them.
#   siren_train (not part of all): SIREN fits of training subjects, one per subject with the val / test recipe,
#   final weights + metrics only (scripts/data/build_siren_dataset.py) -> $TRAIN_OUT/siren_c<C>/; one array of
#   SIREN_TRAIN_TASKS (10) tasks per size, any GPU, 3 days, resumable. SIREN_TRAIN_COHORT: 1k (default: the 1000 IDs
#   of sa_la_lowmotion1400/train_subjects.txt, all also in the 10k list) or 10k (all 10000 of sa_la_lowmotion).
# No sbatch --export: on this cluster it makes the job fail at
#   start ("user env retrieval failed requeued held"), so settings go in as script arguments / script defaults.
# Resubmitting the same jobs resumes them (finished subjects are skipped). SIREN run names carry the compression
# (<split>_c<C>_ho-<holdout>): its --resume finds a run by name in ANY compr_* folder, so names shared across
# compressions made the 12 / 50 % jobs resume the 3 % runs (2026-11-14).
set -u
WHAT=all; DRY=0
for a in "$@"; do
    case "$a" in
        --dry-run) DRY=1 ;;
        singles|siren|gauss|randinit|train|siren_train|all) WHAT="$a" ;;
        *) echo "Usage: $0 [singles|siren|gauss|randinit|train|siren_train|all] [--dry-run]"; exit 2 ;;
    esac
done
BASE=/path/to/compression_results
SINGLE_OUT="$BASE/single_subject"; TRAIN_OUT="$BASE/train_set"; TRAIN_TASKS="${TRAIN_TASKS:-2}"
[ -d implicit_baselines ] && [ -d gaussgen ] || { echo "Error: run from the repository root"; exit 1; }
mkdir -p ~/results/GS_prior/slurm_logs

submit() {                                        # submit (or, with --dry-run, only print) one sbatch command
    echo "+ $*"
    [ "$DRY" = 1 ] || "$@"
}

SIREN=0; GAUSS=0; TRAIN=0; RANDINIT=0; SIREN_TRAIN=0
case "$WHAT" in
    all) SIREN=1; GAUSS=1; TRAIN=1 ;;
    singles) SIREN=1; GAUSS=1 ;;
    siren) SIREN=1 ;;
    gauss) GAUSS=1 ;;
    train) TRAIN=1 ;;
    randinit) RANDINIT=1 ;;
    siren_train) SIREN_TRAIN=1 ;;
esac

for split in val test; do
    for C in 3 12 50; do
        case $C in 3) P=2560 ;; 12) P=10240 ;; 50) P=40960 ;; esac
        for ho in none stride2 stride3 stride4; do
            if [ $SIREN = 1 ]; then
                submit sbatch -J "SR_${split}_c${C}_${ho}" --time=24:00:00 implicit_baselines/slurm/single_subject.sh 100 \
                    --split "$split" --params "$P" --compr-label "$C" --holdout "$ho" --steps 10000 --points 8192 \
                    --out-root "$SINGLE_OUT/siren" --run-name "${split}_c${C}_ho-${ho}"
            fi
            if [ $GAUSS = 1 ]; then                # output: the script's default, $SINGLE_OUT/gauss_<method>/...
                for m in pou additive; do
                    submit sbatch -J "GS_${m}_${split}_c${C}_${ho}" \
                        gaussgen/gaussian_splatting_chol/slurm/single_subject.sh "$m" "$C" "$split" "$ho"
                done
            fi
        done
    done
done
if [ $RANDINIT = 1 ]; then                         # image-free initialisation: gauss_<method>_randinit/
    for split in ${RANDINIT_SPLITS:-val test}; do
        for C in 3 12 50; do
            for ho in ${RANDINIT_HOLDOUTS:-none stride2 stride3 stride4}; do
                for m in pou additive; do
                    submit sbatch -J "GSR_${m}_${split}_c${C}_${ho}"                         gaussgen/gaussian_splatting_chol/slurm/single_subject.sh "$m" "$C" "$split" "$ho" --init random
                done
            done
        done
    done
fi
if [ $SIREN_TRAIN = 1 ]; then                      # widths of the val / test SIRENs at 3 / 12 / 50 %
    COH=${SIREN_TRAIN_COHORT:-1k}
    case "$COH" in
        1k) IDS=(/path/to/worldspace_preprocess/sa_la_lowmotion1400/train_subjects.txt) ;;
        10k) IDS=() ;;
        *) echo "Error: SIREN_TRAIN_COHORT $COH (1k | 10k)"; exit 2 ;;
    esac
    for CW in 3:24 12:49 50:100; do
        C=${CW%%:*}; W=${CW##*:}
        submit sbatch -J "SR_train${COH}_c$C" --array="0-$(( ${SIREN_TRAIN_TASKS:-10} - 1 ))" --exclude=deinosuchus \
            implicit_baselines/slurm/siren_train_set.sbatch "$TRAIN_OUT/siren_c$C" "$W" "$C" "${IDS[@]}"
    done
fi
if [ $TRAIN = 1 ]; then
    for m in pou additive; do
        if [ "$m" = pou ]; then R=mean; else R=additive; fi
        for K in 256 1024 4096; do
            submit sbatch -J "GT_${m}_k$K" --array="0-$((TRAIN_TASKS - 1))" \
                gaussgen/gaussian_splatting_chol/slurm/train_set.sbatch "$TRAIN_OUT/gauss_${m}_k$K" "$K" "$R"
        done
    done
fi
