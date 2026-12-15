# SLURM scripts for the INR baselines

Submit them from the repository root. Each script's header lists its arguments and examples.

| script | runs | cohort argument |
|---|---|---|
| `metalearn.sh <cohort> [tag] [args]` | `metalearn/meta_train.py` | trains on the cohort |
| `feat_grid_cohort.sh <cohort> [tag] [args]` | `feat_grid_cohort/train.py` | trains on the cohort |
| `single_subject.sh <cohort> [tag] [args]` (one GPU; `--array=0-<N-1>` splits the subjects) | `single_subject/train.py` on the val subjects (`--split test` for test) | sizes the networks as for that cohort |
| `finetune.sh metalearn <run> [args]` | `<pipeline>/finetune.py` on the val subjects (`--split test` for test) | (the training run's) |

**Cohorts** (`common.sh`) are the nested training lists:
- `100`: `sa_la_lowmotion400`
- `1k`: `sa_la_lowmotion1400`
- `10k`: `sa_la_lowmotion`

All three folders, under `.../ugurlu_segmentations/worldspace_preprocess`, hold the same 100 validation and 100 test
subjects.

**Epoch schedule.** The multi-subject runs get the same number of optimisation steps in every cohort, equal to 1100
epochs of the 1k cohort:

| cohort | epochs | checkpoints up to epoch | evaluate / last.pt every |
|---|---|---|---|
| 100 | 11000 | 8192 | 100 |
| 1k | 1100 | 1024 | 10 |
| 10k | 110 | 64 | 1 |

To change this, pass `--epochs`, `--last-save-epoch`, `--eval-every` or `--resume-every`.

**GPU:** every script requests one **A40** (46 GB) on the `universe` partition (`--partition=universe
--gres=gpu:a40:1`), so all baselines run on the same GPU type and their timings compare. The other ~48 GB GPUs your
account can use are too few (2 × RTX 6000 Ada) or an older generation without bf16 (RTX 8000); the RTX A6000s sit in
account-restricted partitions.

**Timing.** Fit times are compared on the A40. Every fit records its hardware: the run's `config.json` has
`hardware` (GPU, host, SLURM job / node), and `hardware.json` (one segment per process; a resumed fit can change
GPU) sits in every subject folder of the per-subject loops (SIREN, feature grid, Gaussians) and in the run folder of
the cohort trainers (`cardiac_eval/hardware.py`). Fits that finished before 2026-11-19 were backfilled from `sacct` (`backfilled: true`). Jobs that need only quality numbers run on any GPU
(`--partition=universe,asteroids --gres=gpu:1`): since 2026-11-19, the metalearn fine-tunes
(`scripts/experiments/submit_metalearn_study.sh finetune`) and the SIREN test jobs 352610-352618. Their per-step work
equals that of the A40 SIREN val runs (8192 points per step, same network and schedule), so
`scripts/analysis/plot_cohort_vs_single.py` gives a non-A40 subject the SIREN val run's mean `train_seconds` at each
step (same compression and hold-out; legend: "A40-mapped time"). The feature-grid fine-tunes (2026-11-20) run without hold-out on
the A40 (every checkpoint) and with the hold-outs on any GPU (`submit_feat_grid_cohort_study.sh`, `FT_GPU=any`): a
frozen decoder and a grid of fixed size do the same work per step at every checkpoint and hold-out, so their A40 time is
the run's no-hold-out A40 time at the same step. Caveat: A40 times themselves vary between jobs by up to ~25 % for
the small (3 %) networks, whose steps are bound by the CPU's kernel launches (load of the shared node), ~5 % at 50 %. Anything without such
a reference must run on the A40 to be timed.

**Run names** are fixed: `<cohort>[_<split>]_<size>[_ho-<holdout>][_<tag>]`. Size is `c<100 × param fraction>`, `p<N>`
with `--params N` (a parameter budget given directly, e.g. `--params 2560` = 256 Gaussians × 10 parameters; the
`compr_<c>` folder is then the realised percentage), `c<C>` with `--compr-label C` (names the folder `compr_<C>` too),
or `w<width>` with `--width`. The Gaussian-matched sizes: `--params 2560 --compr-label 3`, `--params 10240
--compr-label 12`, `--params 40960 --compr-label 50` (256 / 1024 / 4096 Gaussians). The hold-out part (`single_subject.sh`) is `--holdout` in its canonical spelling:
`ho-none` (default), `ho-every<K>`, `ho-stride<K>`, `ho-keep<N>`. Examples:
- `metalearn/compr_10/1k_c10`
- `single_subject/compr_50/1k_val_c50_ho-none`
- `single_subject/compr_10/100_val_c10_ho-stride3` (only every 3rd SAX slice fitted, the other 2 of every 3 held out)

Every script passes `--resume`, so resubmitting the same command continues the run. Extra arguments come last and
override the script's defaults.

**Defaults:** the single-subject recipe (`../shared/recipe.py`): SIREN ω 30, depth 5, Adam with cosine decay from 1e-3 to
1e-5 at every compression, 10k steps of 8192 voxels per subject (since 2026-11-19; 5k x 4096 from 2026-11-12; long runs of wide networks need a lower `--lr`). Metalearn uses the same architecture and fine-tuning
optimiser.

Typical sequence for the 1k cohort at 10 %:
```
mkdir -p ~/results/GS_prior/slurm_logs                                       # the job logs (once)
sbatch implicit_baselines/slurm/metalearn.sh 1k                              # -> metalearn/compr_10/1k_c10
sbatch implicit_baselines/slurm/single_subject.sh 1k                         # -> single_subject/compr_10/1k_val_c10_ho-none
sbatch --dependency=afterok:<metalearn job> implicit_baselines/slurm/finetune.sh metalearn 1k_c10
```
Final numbers: the same with `--split test`.

**Environment** (`common.sh`; override any variable from the submitting shell, e.g. `CONDA_ENV=other_env sbatch ...`):

| variable | default |
|---|---|
| `CONDA_ENV` | `gaussprior` (`configs/requirements_gaussprior.txt`) |
| `UKBB_OUT_ROOT` | `~/results/GS_prior` (each baseline in its own folder: `single_subject/`, `metalearn/`, `feat_grid_cohort/`; SLURM job logs in `slurm_logs/`) |
| `PREP_ROOT` | the `worldspace_preprocess` folder |
| `REPO_DIR` | the submit directory |

Before training, every job checks the GPU, the packages, the cached weights of the metric networks and the W&B login. The metrics are the shared ones of `cardiac_eval/`: LPIPS needs `lpips`, FID/KID `torch-fidelity` (the medical extractors of `--fid-extractors`: torch-fidelity-med, `pip install git+https://github.com/niklasbubeck/torch-fidelity-med einops monai-generative gdown`, which replaces torch-fidelity);
cine videos (`--frames` other than `ed`) need `imageio-ffmpeg`.

**Weights & Biases:** every baseline logs to the project `GaussPriors`, one group per experiment (`<baseline>/compr_<c>/<run>`; group the runs table by it for mean ± std lines over subjects), job type = the baseline (`INR_single_subject` -- the W&B name of `single_subject/`, whose folders keep their name --, `metalearn`, `feat_grid_cohort`; gaussgen's Gaussian fits: `GaussPoU_single_subject`, `GaussAdd_single_subject`). Run names are `compr_<c>/<run>` (single-subject: `compr_<c>/<run>/<subject>`), tagged with the baseline, `fit` / `meta-train` / `train`, `compr_<c>`, the run, the split and `images` for runs with stills (+ `--wandb-tags`). Per-subject loops (single-subject fits, fine-tunes, Gaussian fits) log a W&B run only for the first `--wandb-subjects` (default 10) subjects of a cohort since 2026-11-21 (W&B storage: one run per subject with stills had reached > 300 GB); the other subjects log locally only, and the cohort's pooled run is unaffected. Fine-tuning runs (`finetune.sh`) log one W&B run each into their training run's group (tag `finetune`), with every val / test subject's stills (ED-only) or videos (cine) per checkpoint. Single-subject experiments compute FID/KID pooled over subjects per checkpoint step at the end (`metrics_pooled.csv`) and log them to one W&B cohort run per experiment (`<compr_c>/<run>/cohort`; per-subject runs carry no FID/KID); for runs that finished without it: `python -m implicit_baselines.shared.per_subject pooled RUN_DIR` (needs a GPU). The environment needs `wandb` and a `wandb login` for the server of the installed version: wandb >= 0.31 logs to api.forge.coreweave.com.
