# From Fitting to Sampling



https://github.com/user-attachments/assets/a6fe17d3-33ca-4d6e-9ab5-74ccc97e1c39



Code for **"From Fitting to Sampling: Fast and Controllable Generative Gaussian Representations for Sparse Cardiac
MRI"** (Niklas Bubeck\*, Nil Stolt-Ansó\*, Daniel Rueckert; [arXiv:2612.22206](https://arxiv.org/abs/2612.22206),
under review at MIDL 2027).

Project page: https://niklasbubeck.github.io/CMR-Gaussian-Prior/

Routine cardiac MR acquires thick short-axis (SAX) slices with gaps between them. Instead of fitting a continuous
representation to every subject, a conditional flow-matching model generates a set of anisotropic 3D Gaussians
directly from the sparse slices. The set can be rendered at any plane: the acquired slices, withheld slices, long-axis
views. The weight of a rendering loss during training moves the model between a posterior sample and the posterior
mean.

This repository holds the code of the paper: the Gaussian fitter that produces the training targets, the generative
model, the shared evaluation, the baselines and the scripts behind the paper's tables and charts. It holds **no data,
no participant identifiers, no images and no trained weights** (see [Data](#data)).

## Repository

```
gaussgen/                        the package (pip install -e .)
  gaussian_splatting_chol/       the Gaussian fitter of the paper: Cholesky precision, partition-of-unity weighting,
                                 analytic slice-profile PSF; fits the training targets and the per-subject baseline
  gaussian_splatting/            the PSF and render primitives shared with the fitter above (older fitter)
  generative_prior/              the generative model
    model/                       diffusion transformer, register tokens, 3D RoPE
    flow/                        flow matching, Hungarian noise pairing, photometric guidance
    cardiac/                     world-space data, slice conditioning, slice renderer, probes
    scripts/train_cardiac.py     training entry point
  evaluation/                    image metrics used by the scripts
  calid/, dmcvr/                 the two slice-densification baselines (CaLID needs its own checkout and weights)
cardiac_eval/                    evaluation shared by every method: hold-out protocols, planes, PSNR / SSIM / LPIPS /
                                 FID / KID, cohort summaries
implicit_baselines/              implicit baselines: single-subject SIREN, meta-learned initialisation,
                                 cohort feature grid
scripts/
  data/                          build the Gaussian and the SIREN training sets, DINOv2 token store
  eval/                          withheld slices, sampling steps, post-hoc fitting, guidance, variance decomposition,
                                 DMCVR / CaLID on the same protocol, the qualitative figures
  analysis/                      final tables and charts, attention and feature analyses, noise pairing, downstream probes
  benchmarks/                    slice splatting against k-nearest Gaussians (appendix)
  experiments/                   launchers for the runs of configs/experiment_runs.csv and the baseline study
slurm/                           job templates
configs/                         the runs of the paper (experiment_runs.csv), path template, pinned requirements
assets/results/final/            cohort-level numbers behind the paper's tables and charts (no per-subject values)
tests/                           data-free checks (pytest) and GPU checks
docs/                            the project page (index.html, served by GitHub Pages) and the documentation:
                                 data, method-to-code map, how the paper's numbers were produced
```

## Setup

```bash
git clone https://github.com/niklasbubeck/CMR-Gaussian-Prior && cd CMR-Gaussian-Prior
conda create -n gaussgen python=3.11 && conda activate gaussgen
pip install torch --index-url https://download.pytorch.org/whl/cu126     # match your CUDA
pip install -e ".[dev,semantic]"
cp configs/paths.env.example configs/paths.env    # fill in, then:
source configs/paths.env
pytest tests                                      # data-free checks on CPU
```

Training and sampling need a CUDA GPU. The implicit baselines use the environment described at the top of
`configs/requirements_gaussprior.txt`.

## Use

The steps, in order (details and the exact calls: [docs/reproduce.md](docs/reproduce.md)):

1. **Data**: preprocessed world-space SAX stacks of UK Biobank ([docs/data.md](docs/data.md); the preprocessing code
   is not part of this repository).
2. **Targets**: `python scripts/data/build_gaussian_dataset.py run --out <dir>` fits 1,024 Gaussians to every
   training subject.
3. **Training**: `gaussgen/generative_prior/slurm/train_world.sh` (one GPU) or the rows of
   `configs/experiment_runs.csv` through `scripts/experiments/submit_lrz.py`. The paper's model is the row `h2_ot`.
4. **Evaluation**: `python scripts/eval/heldout_world.py --runs <checkpoint> --split test --holdout stride2`.
5. **Tables and charts**: `python scripts/analysis/final_results.py collect | tables | charts`.

## Data

This research has been conducted using the UK Biobank Resource under application number 87802. UK Biobank data cannot be
redistributed, so nothing derived from individual participants is stored here: no images, no fits, no segmentations,
no participant identifiers, no split lists, no per-subject results and no trained weights. `assets/results/final`
contains only statistics aggregated over the 100 test subjects (or the cohort named in each file). Access to the data
goes through UK Biobank (https://www.ukbiobank.ac.uk/enable-your-research).

If you extend this repository, keep it that way: data and results stay outside the repository (`.gitignore` excludes
the usual formats), and UK Biobank asks researchers to check a repository with its
[Git Audit Tool](https://github.com/UK-Biobank/UKB-Git-Audit-Tool) before every push. A workflow runs the tool on the
full history at every push and pull request (`.github/workflows/ukb-audit.yml`); the same check runs locally with
`python .github/scripts/ukb_audit_ci.py <audit tool>/src`, which is the place to catch a problem before it leaves
your machine.

## Citation

```bibtex
@article{bubeck2026fitting,
  title   = {From Fitting to Sampling: Fast and Controllable Generative Gaussian Representations for Sparse Cardiac MRI},
  author  = {Bubeck, Niklas and Stolt-Ans{\'o}, Nil and Rueckert, Daniel},
  journal = {arXiv preprint arXiv:2612.22206},
  year    = {2026}
}
```

## License

Apache 2.0 (see `LICENSE`). Code taken from other projects keeps its own licence (the original Gaussian fitting code
is MIT): see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). CaLID is used from its original source and is not included.
