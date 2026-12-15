# Data

Everything the code reads is derived from UK Biobank cardiac MR and lives outside the repository. Access requires an
approved UK Biobank application (https://www.ukbiobank.ac.uk/enable-your-research); handle the data under the terms of
that application. This page lists what the code expects and which script builds each derived artifact.

## Preprocessed stacks (input)

The code reads a *preprocessed directory*: one folder per subject in a shared world frame (millimetres; the heart
centred and rotated so that the vector from the left-ventricular to the right-ventricular blood pool lies along x and
the normal of the mid-ventricular slice along z, as described in the paper's appendix).

```
<prep>/<subject>/SAX.nii.gz            the SAX cine, uint8 (intensities clipped at the 99.5th percentile)
<prep>/<subject>/SAX_region.nii.gz     the sampling region: the voxels that are fitted and scored
<prep>/<subject>/LAX_<view>.nii.gz     2ch / 3ch / 4ch long-axis views and their region masks (evaluation only)
<prep>/train_subjects.txt, val_subjects.txt, test_subjects.txt      one subject per line, disjoint
```

The paper uses three nested training cohorts (100, 1,000 and 10,000 subjects) with the same 100 validation and 100
test subjects; the job templates call them `100`, `1k` and `10k` (`implicit_baselines/slurm/common.sh`, `PREP_ROOT`).

The preprocessing that writes this directory from the UK Biobank NIfTI files is not part of this repository. The split
lists contain participant identifiers and must never be committed.

## Derived artifacts

| artifact | script |
|---|---|
| Gaussian training set: `<out>/<subject>/gaussians.npz`, `meta.json`, `config.json`, `index.csv` | `scripts/data/build_gaussian_dataset.py` (layout in its docstring; job template `slurm/build_gaussian_dataset.sbatch`) |
| SIREN training set (for the weight-space baseline) | `scripts/data/build_siren_dataset.py` |
| DINOv2 token store of the SAX stacks (ablation rows a / b, feature comparisons) | `scripts/data/pack_dinov2_semantic.py` |
| per-subject fits of the validation / test subjects (the fitting baseline, the target-fit reference) | `python -m gaussgen.gaussian_splatting_chol.implemented.fit` (`gaussgen/gaussian_splatting_chol/slurm/single_subject.sh`) |

The training pairs are read by `gaussgen/generative_prior/cardiac/data_world.py`: the fits as targets (10 channels per
Gaussian: centre, Cholesky factor of the precision, intensity) and the stacks they were fitted to as conditioning.

## Locations

Paths are command-line arguments or environment variables; nothing is hard-coded to a machine.
`configs/paths.env.example` is the template for the variables of `gaussgen/paths.py`; the baseline job templates read
`PREP_ROOT`, `UKBB_OUT_ROOT` and `CONDA_ENV` (`implicit_baselines/slurm/common.sh`). Placeholders such as
`/path/to/compression_results` in the job templates stand for your own locations.

## External code and weights

* **CaLID** (baseline): its code and checkpoints from the CaLID authors, under `$GAUSSGEN_CALID_ROOT`.
* **DMCVR** (baseline): the network code is in `gaussgen/dmcvr`; the checkpoint path is set in
  `gaussgen/dmcvr/model.py`. No weights are distributed here.
* **DINOv2**: downloaded by `transformers` on first use.
* **ViTa** (downstream comparison): its code and checkpoint, see `scripts/analysis/vita_subject_features.py`.
* **Weight-space diffusion over SIRENs** (baseline): trained outside this repository on the SIREN training set; its
  samples are scored by `scripts/eval/inr_prior_samples_eval.py`.

## Older data path

`gaussgen/generative_prior/cardiac/data_lmdb.py` and the related options of `train_cardiac.py` read packed LMDB stores
of an earlier version of the project (16,384 Gaussians per subject). They are kept so that the training script is
unchanged, but the scripts that built those stores are not part of this release and the paper does not use them.
