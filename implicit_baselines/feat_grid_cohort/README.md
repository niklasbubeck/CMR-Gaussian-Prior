# Cohort feature-grid baseline (`feat_grid_cohort`) for UK Biobank cine CMR

A **Neural Volumes-style** model (Lombardi et al. 2019) in plain PyTorch: every subject is a dense multi-level 3D
feature grid, and one MLP shared by the whole cohort decodes it. All pipelines share the data pipeline, PSF forward model, run layout, logging and evaluation code
(`../shared`).

## Model (`models.py`)
- **Per subject: a multi-level grid.** `--grid-levels` (3) dense levels of C features (`--grid-features`, 2) per
  vertex, each level with half the cell size of the previous one, read by trilinear interpolation (`F.grid_sample`,
  `align_corners=True`) and concatenated. The grids are the subject's whole representation.
- **Disc coordinates** (`--grid-coords disc`, the cohort default; `cartesian` also available): the
  in-plane sampling disc is mapped onto a square by the equal-area concentric map (Shirley & Chiu), so every cell
  covers the same area of the disc and no parameters sit outside it; z is linear.
- **One box for every subject** (normalised coordinates, origin at the LV centre): x, y in [-1, 1] (the sampling
  cylinder); z the training cohort's SAX region pixels (2nd percentile of the lowest, 98th of the highest), widened by
  2σ of the through-plane PSF. A vertex therefore means roughly the same anatomy in every subject, and the mean
  training grid is a meaningful population model. Points outside the box (long-axis planes, PSF tails) read the
  boundary features (`padding_mode="border"`).
- **Shared decoder:** the L × C features (+ the position with `--mlp-coord-freqs`, default none) → `--mlp-width` (64)
  sine (`--mlp-activation`, ω = `--mlp-omega` 30, SIREN-initialised; `relu` also available) × `--mlp-depth` (2) → 1.
  **Not counted** in the per-subject budget: like the Gaussian prior's network, it is amortised over the cohort.
- **Size:** `--params N` (or `--param-fraction`) is the budget of one subject's grids: the finest cell size whose
  levels together hold C × vertices closest to N (slightly above at times). Defaults (disc, 3 levels × 2 features),
  100-subject box: 2560 → 4×4×3, 7×7×4, 12×12×7 vertices (finest cells ~16 / 19 mm, 2504 params), 10240 → 6×6×4,
  10×10×7, 19×19×12 (~10 mm, 10352), 40960 → 8×8×6, 15×15×11, 29×29×21 (~6 mm, 41040).
- **Defaults** are the 2026-11-19 local sweep's best (100 training subjects, 12 %; scored by frozen-decoder inference
  on 3 val subjects): disc 3 × 2, sine 64 × 2 on the features only, decoder lr 3e-4, grid lr 3e-2, grid prior 1e-3.
  The other layouts (1 × 4, 1 × 8, 2 × 4, 3 × 4, 4 × 2), ReLU, width 32 / 128, depth 3 and ω 10 were 0.4–1.9 dB worse.

## Training (`train.py`, `../slurm/feat_grid_cohort.sh`)
As `../metalearn`: 4 subjects × 8192 region voxels × 16 PSF samples per step; decoder Adam 3e-4,
grids SparseAdam 3e-2 (`nn.Embedding` with sparse gradients: only a batch's subjects are updated) with an L2 prior
1e-3 × mean f² (`--grid-reg`), both decaying
exponentially to 1 %; 524,288 (2^19) steps for every cohort, `checkpoints/step_<s>.pt` at 0 and every power of two,
1, 2, 4, …, 524,288 (decoder,
mean grid and, up to 512 MB, every training grid); `last.pt` for `--resume` about every 2k steps (`--resume-every`,
at epoch ends); whole-subject evaluation of training subjects with the mean and their learned grids every 10k steps
(`--eval-every`) and at every checkpoint; CSV logs, W&B, `learning_curves.png`; `config.json` with `hardware` and
`hardware.json` (the GPU / node of every (re)start; `../../cardiac_eval/README.md`, Hardware and fit times).

## Inference (`finetune_single.py`, `../slurm/finetune_single.sh`)
Every unseen subject gets its own grid (the mean training grid by default; `--grid-start random | zeros`), optimised through
the **frozen** decoder of a checkpoint with exactly the single-subject loop of every other method
(`../shared/per_subject.py`): 10k steps × 8192 voxels × 16 PSF samples, the same seed and voxel draws, Adam (default
lr 0.03) with a 50-step warm-up and exponential decay to 1 %, evaluations from step 1, fit times,
hold-outs, cohort statistics, resume / shards. `finetune_single.sh` detects `feat_grid_cohort` runs from their `config.json`.

## Compression study (`../../scripts/experiments/submit_feat_grid_cohort_study.sh`)
`train`: 100 / 1k / 10k training subjects × 3 / 12 / 50 % (2560 / 10240 / 40960 grid parameters) →
`compression_results/feat_grid_cohort/compr_<C>/<cohort>_c<C>/`; `finetune`: the val subjects from every step checkpoint,
into `<run>/finetune_single/`, where `scripts/analysis/plot_cohort_vs_single.py` finds them.
