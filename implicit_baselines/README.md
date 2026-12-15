# Implicit baselines

The implicit baselines of the paper, on the same data pipeline, forward model and evaluation (`cardiac_eval`):

| folder | baseline |
|---|---|
| `single_subject/` | a SIREN fitted to each subject from scratch; with `--init-checkpoint` from a meta-learned initialisation |
| `metalearn/` | Reptile meta-learning of the SIREN initialisation |
| `feat_grid_cohort/` | cohort feature grid: one grid per subject, one decoder shared by the cohort |
| `shared/` | data, sampling, PSF, sizing, run handling |
| `slurm/` | job templates (`slurm/README.md`) |

## Data

Read directly from a preprocessed directory (format ≥ 9), no preprocessing code needed:
- **Subjects**: from the split lists of the data directory, `train_subjects.txt`, `val_subjects.txt` and
  `test_subjects.txt` (one ID per line, pairwise disjoint; each used in ascending ID order). Training takes
  `--start-index i --n-subjects n` of `train_subjects.txt` (subjects `i .. i+n-1`; without `--n-subjects` the whole
  list from `i`): exactly `n` subjects are loaded. The run records the selection, with the three lists, in
  `subjects.json`; `finetune.py --split val|test` (default val) `--start-index / --n-subjects` (default all) resolve
  against the stored list of that split, and the output folder is `finetune_<split>_s<i>_n<n>_ho-<holdout>` (`--holdout`: `ho-none`, `ho-every2`, `ho-stride3`, ...).
- **Images**: only `SAX.nii.gz` and `SAX_region.nii.gz` per subject (segmentations and long-axis views are never
  read): the full uint8 crops (end-diastole only by default, `--frames all`, or a stride `--frames 5`) and the sampling-region masks, on
  the GPU (`--data-device cuda`, the default) or in pinned host RAM (`cpu`). About 5.8 MB per subject with all 50
  frames.
- **Sampling**: `shared.sampler.VoxelSampler` in epoch order (every subject once per epoch; each batch a function of
  the seed and step, so resuming is exact). Each step draws `--subjects-per-batch` subjects × `--points-per-subject`
  voxels, uniform over each subject's region pixels and frames.
- **Network input** (`shared.coords`, fixed physical scales, the same for every run and subject): x, y in the
  canonical pose divided by the sampling radius of the preprocessing (100 mm), z by 100 mm, t = frame / T in [0, 1),
  mapped to `(x, y, z, sin 2πt, cos 2πt)` (`--time-mode periodic`, the default). Stored in `config.json` and reused by
  `finetune.py`.
- **Point-spread function** (`shared.psf`): each acquired pixel is the slice-profile-weighted integral of the
  intensity, approximated by Monte Carlo as in NeSVoR (Xu et al. 2023): `--psf-samples` (16) Gaussian offsets per
  voxel, FWHM `--psf-inplane-fwhm` (1 px) in-plane and `--psf-thickness-mm` (8 mm) along the slice normal, the
  decoder's outputs averaged. The decoder runs at `points × samples` points per subject and step. `--psf-samples 0`
  samples the pixel centres. Evaluation renders through the same forward model.
- **Long-axis views (evaluation only)**: `--la-views` (2ch, 3ch, 4ch by default) loads `LAX_<view>.nii.gz` and its
  region mask for the evaluated subjects only (the video subjects in training, all subjects in fine-tuning). They are
  never trained on: rendering a network along them is an interpolation test across the SAX slices with ground truth.
  Each LA plane is rendered through its own PSF: the view's own pixel axes and normal, 6 mm thickness
  (`--psf-la-thickness-mm`; UK Biobank LAX cines are 6 mm slices).
