# How the paper's numbers were produced

All results are on the 100 test subjects at end-diastole, on one GPU per job. The calls below are the ones our job
files made, with machine-specific paths replaced by placeholders: `$PREP` the preprocessed directory
([data.md](data.md)), `$R` a checkpoint of the generative model, `$OUT` an output folder. The job files themselves are
not included, because they only add queueing for our cluster.

## Training

The runs of the paper are the rows of `configs/experiment_runs.csv` (flags, steps and batch size per run):

```bash
python scripts/experiments/smoke_runs.py --gpus 0 --steps 1000       # a short run of every row, to check the flags
python scripts/experiments/submit_lrz.py                             # submits the rows through slurm/lrz_train.sbatch
sbatch gaussgen/generative_prior/slurm/train_world.sh 1k 1024 base   # a single run on one GPU
```

The paper's model is the row `h2_ot`; `h2_final` is its control with independent noise pairing; rows `a` to `d` and
`h2` are the ablation.

## Our model

```bash
# withheld slices: every 2nd / 3rd / 4th slice given; 10 sampling steps (main and sparsity tables), 50 (ablation, sweeps)
python scripts/eval/heldout_world.py --runs $R --split test --holdout stride2 --subjects 100 --steps 10 \
    --montage-subjects 0 --wandb disabled --out $OUT/ours/test_stride2_s10

# quality against the number of sampling steps
python scripts/eval/presentation_steps.py --run $R --split test --holdout stride2 --subjects 100 \
    --steps-list 1,2,3,5,10,25,50,100 --out $OUT/ours/steps_sweep.json

# error decomposition per rendering-loss weight (4 samples per subject)
python scripts/eval/variance_decomposition.py --split test --subjects 100 --seeds 4 --steps 50 \
    --out $OUT/pd/variance_decomposition.json --weights <label>=<checkpoint> ...

# the prior as an initialisation: post-hoc fitting from a sample, guided sampling
python scripts/eval/posthoc_fit.py --run $R --sample-steps 5 -- --data-dir $PREP --split test --n-subjects 100 \
    --holdout stride2 --num-gaussians 1024 --trainer splat --render pou --out-root $OUT/posthoc
python scripts/eval/posthoc_guided.py --help
```

## Baselines

```bash
# single-subject SIREN, and the same fit started from the meta-learned initialisation
python implicit_baselines/single_subject/train.py <cohort arguments> --holdout stride2 --depth 5 --width 49 --out-root $OUT/siren
python implicit_baselines/single_subject/train.py <cohort arguments> --holdout stride2 --depth 5 --width 49 \
    --init-checkpoint <metalearn run>/checkpoints/step_0001000.pt --out-root $OUT/metalearn

# cohort feature grid: a grid optimised through the frozen decoder
python implicit_baselines/feat_grid_cohort/finetune_single.py <cohort arguments> --holdout-every stride2 \
    --decoder-checkpoint <feat_grid_cohort run>/checkpoints/step_0065536.pt --param-fraction 0.1 --lr 0.03 --out-root $OUT/feat_grid_cohort

# single-subject Gaussian fitting
python -m gaussgen.gaussian_splatting_chol.implemented.fit --help

# DMCVR and CaLID with 10 sampling steps, on the same protocol
python scripts/eval/dmcvr_heldout.py --split test --holdout stride2 --ddim-steps 10 --run $R --out $OUT/dmcvr
python scripts/eval/dmcvr_heldout.py --split test --holdout stride2 --run $R --out $OUT/dmcvr --aggregate
python scripts/eval/calid_heldout.py --stage export    --split test --holdout stride2 --run $R --out $OUT/calid
python scripts/eval/calid_heldout.py --stage score     --split test --holdout stride2 --run $R --out $OUT/calid
python scripts/eval/calid_heldout.py --stage aggregate --split test --holdout stride2 --run $R --out $OUT/calid
```

Training the cohort baselines: `implicit_baselines/slurm/README.md` and the launchers in `scripts/experiments/`.

## Tables and charts

```bash
python scripts/analysis/final_results.py collect      # evaluation folders -> assets/results/final
python scripts/analysis/final_results.py tables       # -> assets/results/final/tables/*.tex
python scripts/analysis/final_results.py charts       # -> assets/visuals/final
```

`collect` expects the evaluation folders in the layout named in the script's docstring. `assets/results/final` in this
repository contains the cohort-level files it wrote for the paper. Per-subject files are left out, so the charts that
draw a spread over subjects (attention, RoPE channels) need your own evaluation outputs.

## Analyses of the appendix

```bash
python scripts/analysis/paper_attention.py --help            # attention statistics per layer
python scripts/analysis/paper_attention_queries.py --help    # where three query Gaussians look
python scripts/analysis/h2_pca_render.py --help              # feature maps rendered on SAX and long-axis planes
python scripts/analysis/h2_subject_features.py --help        # subject-level features for the downstream probes
python scripts/analysis/downstream_probes.py --help          # ridge / logistic probes
python scripts/analysis/pairing_mechanism.py --help          # independent against Hungarian noise pairing
python scripts/benchmarks/bench_splat_vs_knn.py --help       # slice splatting against k-nearest Gaussians
```
