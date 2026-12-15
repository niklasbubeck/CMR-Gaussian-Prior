# Single-subject INR baseline for UK Biobank cine CMR

Organised like `../metalearn`. Both use the same data pipeline, PSF forward model, run
layout, logging and evaluation code (`../shared`), so the baselines can be compared directly.

## Paradigm: one network per subject
The classic per-scene INR: a coordinate MLP `f(x, y, z, t) -> intensity` is fitted from a random initialisation to the cine of **one** subject, with no prior from other subjects. This is the reference the multi-subject pipelines are measured against.

A run fits a **cohort** -- by default every subject of `val_subjects.txt` (`--split test` for the test subjects, the ones the multi-subject fine-tuning scripts fit) -- one network per subject, one subject after another, and summarises the metrics over the subjects (`../shared/cohort.py`): mean, std, min, median and max per metric and evaluation step, FID / KID pooled over the
subjects. The loop is `../shared/per_subject.py`.

- **Training**: Adam (the recipe below) on random voxels of the subject's sampling region (`--points` per step), each predicted through the point-spread function (`--psf-samples` Monte Carlo samples of the slice profile, averaged).
- **Model**: the options, names, defaults and initialisation of `../metalearn`. With the same settings (and the same fixed coordinate scales; for the default width the same `--size-cohort` as the metalearn run's training range), step 0 here is exactly a metalearn epoch-0 network, so a single-subject run is metalearn's fine-tuning from a random init, run for longer.
- **Hold-outs**: `--holdout every2` (the evaluation protocol; `every<K>` / `--holdout-every K`: slices `k % K == K // 2`, 1 in every K), `stride<K>` (1 slice in every K fitted, the other K - 1 held out; the leftover slices are split over both ends of the stack, the larger half at the end; `stride2` = `every2`) or `keep<N>` (N slices spread over the stack kept, the rest held out) keeps SAX slices out of training and evaluates them separately, next to their linear-interpolation reference `*_holdout_linear` (interpolation between slices).

## Recipe (locked in: `../shared/recipe.py`)
The architecture comes from the single-subject search of 2026-11-07 (40 runs on 3 subjects at 10 / 50 / 100 %
compression, then 100k-step runs on 10 subjects); the optimiser and length from the lr × length test of 2026-11-12
("schedule A": first val subject, no hold-out, 3 / 12 / 50 % = 2560 / 10240 / 40960 params, 1k-50k steps):
- **Architecture**: SIREN (sine, `--omega` **30**), `--depth` 5, no encoding, width from `--param-fraction` / `--params`.
- **Optimiser**: Adam (`--lr`), linear warm-up over 0.5 % of the steps (25 of 5k), cosine decay to 0.01 × lr: **1e-3 → 1e-5
  at every compression**. 1e-3 beat 1e-4 at 3 / 12 % at every length (+0.2-0.85 dB) and at 50 % up to 10k steps; ending
  at 1e-6 instead of 1e-5 changed nothing. Wide networks at 1e-3 collapse in long runs: at 50 % the 25k / 50k-step runs
  blew up after ~6-7k steps (a warning is printed for long runs of wide networks; pass a lower `--lr`, 1e-4 was
  stable). Until 2026-11-12 the peak lr followed the compression (1e-3 / 3e-4 / 2e-4 at 10 / 50 / 100 %) over 100k steps.
- **Length**: **5k steps** of 4096 voxels × 16 PSF samples, within 0.6-0.8 dB of 50k steps at a tenth of the time (each
  doubling of the length gains about half the previous one, most of it in the cosine tail); evaluation at the
  checkpoints (16, 32, …, 4096), every 5000 steps and at the end. The long-axis PSNR depends on neither the lr nor the
  length.
- **Search results**: ω 30 beat ω 10 / 20 / 40 and Fourier features + ReLU (with Adam or Muon) on all 3 subjects. The
  margins are ~0.1 dB at 50 / 100 % and 0.2-1.4 dB at 10 %. Muon never beat Adam for SIREN.
- **Shared with metalearn**: the same architecture, plus the optimiser and schedule of `../metalearn/finetune.py`.

## Files
| file | content | counterpart |
|---|---|---|
| `train.py` | the SIREN spec: model, recipe optimiser and size; runs `../shared/per_subject.py` | - |
| `models.py` | coordinate MLP (`ModelConfig`, `add_model_args`), encodings, activations, time features | `../metalearn` |
| `../shared/per_subject.py` | the loop: cohort and shards, per-subject training, power-of-2 step checkpoints, `last.pt`, evaluation + videos, W&B | - |
| `../shared/cohort.py` | the cohort statistics: `metrics.csv`, `metrics_subjects.csv`, `metrics_train.csv`, `cohort_summary.csv`, `metrics_pooled.csv` (FID/KID pooled over subjects per checkpoint step), curves | `../shared/evaluation.py` `collect` |

Model-agnostic code comes from `../shared` (see its `__init__.py`).

## Data
See `../README.md`, Data; one subject at a time:
- **Cohort**: `--split val|test|train` (default val) with `--start-index I --n-subjects N` (default: the whole list; indices into `<split>_subjects.txt` of the data directory, in ascending ID order), or `--subjects ID ...` (any subject folders); recorded in `subjects.json`. To fit the subjects of a multi-subject run's fine-tuning range, use the same `--split` and indices. Large cohorts can be split over jobs by index range.
- **Images**: the SAX crop and sampling region of the current subject only, on the GPU (or `--data-device cpu`); `--frames ed` (default: end-diastole only) `| all | <stride>`.
- **Network input**: the same fixed scales as the other pipelines (x, y / sampling radius, z / 100 mm, t = frame / T, then `(x, y, z, sin 2πt, cos 2πt)`).
- **PSF**: `--psf-samples` (16), `--psf-inplane-fwhm` (1 px), `--psf-thickness-mm` (8 mm); evaluation renders through the same forward model.
- **Long-axis views** (evaluation only, `--la-views`): the subject's 2ch / 3ch / 4ch cines and regions, never fitted, rendered through their own PSF (the view's axes and normal, `--psf-la-thickness-mm` 6 mm): `psnr_la`, `ssim_la` and LA videos -- interpolation across the SAX slices with ground truth.

## Steps, checkpoints and evaluation
- **Evaluations and checkpoints**: every evaluation also saves `checkpoints/step_<s>.pt`: step 0 (random init), `--first-eval-step` × 2^k below `--steps` (1, 2, 4, …), every `--eval-every` (5000) steps and the last step (since 2026-11-19; before, checkpoints only at 16 × 2^k and step 0). Evaluation renders use 128 PSF samples per pixel (`shared/render.py` `EVAL_PSF_SAMPLES`; training: `--psf-samples`).
- **Length**: `--steps` (default 10000, 8192 voxels per step `--points`; 5000 x 4096 before 2026-11-19).
- **Resuming**: each subject's `checkpoints/last.pt` holds its full state and is written every `--resume-every` (1000) steps and at the end. `--run-name X --resume` continues the cohort: finished subjects (`<subject>/DONE`) are skipped, an interrupted one continues from its `last.pt`; options given on the command line override the stored ones (a larger `--steps` continues the finished subjects too).
- **Initialisation**: every subject starts from the same network (`--model-seed`) and the same voxel-draw seed (`--seed`).
- **Evaluation**: at every checkpoint step, every `--eval-every` steps (default 0: only at checkpoints) and at the last step:
  - `shared.evaluation.Evaluator` with the repository's shared metrics (`cardiac_eval/`, README there: [0, 1] intensities; **PSNR over the sampling region only**; SSIM, LPIPS, FID and KID on whole images with everything outside the region black, the ground truth included) and the fine-tuning scripts' metric names: `psnr`, `ssim`, `lpips` (fitted slices), `*_holdout` (held-out slices, `--holdout`), `*_holdout_linear` (their linear-interpolation reference), `*_la` (long-axis views), and `fid_/kid_` for `recon`, `holdout`, `holdout_linear`, `interp` and `la` (`--metrics`, `--eval-frame-stride`, `--fid-frame-stride`, `--fid-extractors`: `inception-v3-compat` by default, or the medical extractors of torch-fidelity-med, e.g. `radimagenet-resnet50`, named `fid_radimagenet_<set>`);
  - `--volume-eval`: the whole subject (all SAX slices and LA views, all loaded frames) rendered for the videos and stills (its PSNR is not logged: it equals `psnr` / `psnr_la` unless slices are held out or `--eval-frame-stride` > 1); videos and stills (ground truth | INR; SAX and LA) of the first `--video-subjects` (2) subjects in `videos/` and on W&B; the renderings of every subject as NIfTI in `predictions/` at the final step (`--save-nifti`, default **true** here: these are the subjects' own fits, unlike the multi-subject training runs; `--nifti-steps all`: at every evaluation);
  - FID / KID are not computed per subject (a handful of images): the cohort summary pools the final step's features of all subjects (`<subject>/features_final.pt`), and `metrics_pooled.csv` pools every checkpoint step, as the fine-tuning scripts pool their subjects;
  - `--previews` saves PNGs.

## Architecture, size and initialisation (shared by all pipelines: `../shared/layers.py`, `../shared/sizing.py`)
- **Network**: (x, y, z, t) → (x, y, z, sin 2πt, cos 2πt) → encoding → `--depth` (5) hidden layers of `--width` with
  `--activation` → linear output. Default: **SIREN** (sine, `--omega` 30: the recipe) without encoding.
- **Encodings** replace the inputs (no concatenation): `nerf` sin / cos(2ᵏπp), k < `--n-freqs` (7) per spatial input and
  k < `--n-freqs-time` (4) per time feature (58 dims); `fourier` sin / cos(2π p B), B (5, `--n-features` 256) with
  N(0, `--sigma`² = 4²) spatial and N(0, `--sigma-time`² = 1) time rows, fixed by `--model-seed` (512 dims).
- **Width** (without `--width`): `--params N` parameters (e.g. 2560 / 10240 / 40960, the parameters of 256 / 1024 / 4096 Gaussians: widths 24 / 49 / 100, 2569 / 10144 / 41101 params), else `--param-fraction` (10 %) of a typical subject's voxels (here: of the `--size-cohort` range of `train_subjects.txt`, else of its first 100 subjects with 10 slices) -- mean region pixels per
  SAX slice × slices × loaded frames -- at fixed depth; see `../shared/sizing.py`. About 9,300 px/slice and 9 slices
  here: width 44 (8 k params) with the default `--frames ed`, 144 with `--frames 5`, 320 (0.41 M params) with `--frames all`.
- **Initialisation**: biases U(±1/√fan_in); sine: first layer U(±1/fan_in), later layers and the output
  U(±√(6/fan_in)/ω); ReLU-like: He normal N(0, 2/fan_in), output U(±1/√fan_in); tanh: Xavier normal; gauss / softplus:
  U(±1/√fan_in).
- **Optimizer** (`../shared/optim.py`): `--optimizer adam` (default) or `muon`, the hybrid of McGinnis et al. (ICML
  2026, "Optimizing Rank for High-Fidelity INRs", after Jordan et al. 2024): Muon (`torch.optim.Muon`: Nesterov
  momentum `--muon-momentum` 0.95, `--muon-ns-steps` 5 Newton-Schulz steps, no weight decay, `--muon-lr`, per-matrix
  scaling `--muon-scale original|rms`) on the hidden-to-hidden weight matrices, Adam (`--lr`) on everything else (input
  and output matrices, biases, encodings). It keeps the hidden layers' stable rank from collapsing; the paper's
  learning-rate picks were e.g. Muon 3e-3 / Adam 1e-3 for SIREN and 0.1 / 1e-2 for ReLU + Fourier features. Needs
  depth >= 2.
- **Results layout**: `<out-root>/compr_<c>/<run-name>/`, out-root `~/Documents/results/Gauss_prior/<pipeline>` (or
  `$UKBB_OUT_ROOT/<pipeline>`), c = `--param-fraction` in % (with an explicit `--width` or `--params` the realised %; `--compr-label C`: C), run-name the
  start time `YY.MM.DD-HH.MM.SS.mmm` unless given. `--resume --run-name X` and `finetune.py --train-run <out-root>/X`
  find X under any `compr_*` folder. Inside a run, everything subject-specific goes to `<subject ID>/` (a
  single-subject run's checkpoints and logs; videos, stills, NIfTI predictions, previews; fine-tuning: each
  subject's fitted code / weights and metrics in `<finetune>/<subject>/epoch_<e>/`); config, subjects, shared
  checkpoints, aggregate logs and `learning_curves.png` (redrawn at every evaluation) stay at the top.

## Usage
On the cluster: `../slurm/single_subject.sh` (a job array sharing one run folder via `--shard`; see `../slurm/README.md`).
```
python single_subject/train.py --data-dir DIR --split val --size-cohort 0 100                 # all validation subjects, the recipe
python single_subject/train.py --data-dir DIR --split test --start-index 0 --n-subjects 50 --name-suffix test_a   # a range, e.g. one job of several
python single_subject/train.py --data-dir DIR --subjects <ID> <ID> --steps 32768
python single_subject/train.py --run-name <name> --resume                                       # continue an interrupted cohort
python single_subject/train.py --run-name <name> --resume --steps 140000   # train every subject for longer
```

## Outputs (`<out-root>/compr_<c>/<run-name>/`, see the results layout above)
- `config.json`: all options; the resolved precision, coordinate scales and PSF; `hardware` (GPU, host, SLURM job / node). `subjects.json`: the cohort (split, range, IDs) and the three split lists.
- The cohort (`cohort.py`; rewritten after every finished subject, so a partial cohort has them too):
  - `cohort_summary.csv`: the finished subjects at the final step, one row per metric -- `over subjects`: n, mean, std, min, median, max (`psnr`, `ssim`, `psnr_holdout`, `psnr_la` and per view, `ssim_la`, the optimisation time `train_seconds`); `pooled`: `fid_/kid_<set>` over all of them (value in the mean column);
  - `metrics.csv`: per evaluation step, `n_subjects` and `<metric>_{mean,std,min,median,max}`;
  - `metrics_subjects.csv`: every evaluation row of every subject; `metrics_train.csv`: training loss and batch PSNR per logged step, mean / std over the subjects;
  - `learning_curves.png`: mean ± std over the subjects against the step and the optimisation time (+ the pooled FID / KID);
  - `metrics_pooled.csv` (once the whole cohort is finished, `--pooled-fid true`): FID / KID pooled over all subjects at every checkpoint step (`step`, `n_subjects`, `fid_<set>`, `kid_<set>[_std]`). Per-subject FID / KID rest on ~10 images and mean little; pooling needs every subject's features at the same step, so they are recomputed at the end from the saved checkpoints (each network renders the evaluation planes again, deterministically, features kept in memory only) -- nothing extra is stored during training. Costs about one evaluation per subject and checkpoint. For runs that finished without it: `python -m implicit_baselines.shared.per_subject pooled RUN_DIR [RUN_DIR ...]` (GPU; from the repository root).
- `<subject>/`: `log_train.csv` (every `--log-every` (100) steps: mean ± std over those steps of the loss, batch PSNR and gradient norm; learning rate; throughput; GPU memory), `log_eval.csv` (one row per evaluation), `learning_curves.png`, `checkpoints/`, `features_final.pt`, `hardware.json` (the GPU / node of every process that fitted the subject: the fit time is an A40 time only there; `../../cardiac_eval/README.md`, Hardware and fit times), `videos/` (`step<s>[_la].png`, plus `.mp4` with more than one frame loaded), `previews/`, `predictions/` (`step<s>_INR_sax.nii.gz`, `_la2ch` ...) and `DONE`.
- `wandb/`: one W&B run per subject, grouped by experiment (`INR_single_subject/compr_<c>/<run-name>`; group by it in the runs table for mean ± std lines), job type and first tag `INR_single_subject` (the W&B name of this baseline, `cardiac_eval.wandb_log.BASELINE_NAMES`; its folders stay `single_subject/`), tagged `images` when it logged stills (every subject by default, `--video-subjects`); all panels against the step; per-subject FID / KID are not sent to W&B (only `log_eval.csv`). Plus one cohort run per experiment (`<compr_c>/<run>/cohort`, tag `cohort`), logged once the pooled FID / KID are computed: `pooled/*` (FID / KID over all subjects per checkpoint step) and `cohort/<metric>_{mean,std}` (PSNR / SSIM over the subjects per evaluation step); its id is in `wandb_cohort_id.txt`. `DONE` when the whole cohort is finished.

## Performance
- **Data**: on the GPU by default, or pinned RAM with a prefetch thread (`--data-device cpu`).
- **Precision**: `--precision auto` uses bf16 for relu-like activations and fp32 for sine/gauss. `fp16` runs with loss scaling. Encodings, the output layer and the loss are always fp32.
- **Other**: `--compile auto` compiles the network when triton is available; fused Adam on CUDA. A 5 × 256 sine network with 4096 voxels × 16 PSF samples took about 0.9 GB.
