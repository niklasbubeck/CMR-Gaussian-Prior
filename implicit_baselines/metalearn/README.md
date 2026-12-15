# Meta-learned INR initialisation (Reptile) for UK Biobank cine CMR

Organised like `../single_subject`, so the baselines can be compared directly. They use the
same data pipeline, PSF forward model, run layout, checkpoint schedule, logging, fine-tuning outputs, metrics and
evaluation code (`../shared`).

## Paradigm: Reptile
**Reptile** (Nichol, Achiam & Schulman 2018, *On First-Order Meta-Learning Algorithms*) on all weights of a coordinate
MLP, as in *Learned Initializations for Optimizing Coordinate-Based Neural Representations* (Tancik et al., CVPR 2021).

- **Task**: one subject's cine, `(x, y, z, cardiac phase) -> intensity`.
- **Inner loop**: `--inner-steps` K (**32**) steps of the fine-tuning optimiser from the shared init θ on random voxels
  of the subject: per-subject Adam with fresh moments, constant `--inner-lr` (default: the recipe's fine-tuning lr,
  1e-3), `--inner-points` (1024) voxels per step. So the inner loop
  is the start of the fine-tuning that `finetune.py` runs, and θ is meta-trained for the procedure it is used with.
  `--inner-optimizer sgd` (with an explicit `--inner-lr`) for plain gradient descent. `--inner-lr-schedule
  exponential|cosine|linear` makes inner step t use the lr of step t of a fine-tuning run of `--inner-schedule-steps`
  (10k) steps decaying to `--inner-lr-min-factor` × `--inner-lr` (no warm-up), e.g. 1e-4 → 1e-5: the inner loop is
  then exactly the first K steps of that run.
- **Monitoring on the cluster** (`../slurm/metalearn.sh` with `MONITOR=1`): `finetune.py --watch` in the same job
  fine-tunes the first 4 val subjects from every new checkpoint (10k steps × 8192 points, 1e-4 → 1e-5 exponential).
- **Outer loop**: move θ towards the adapted weights of a meta-batch of subjects. The pseudo-gradient
  `θ − mean_s φ_K,s` goes to the outer optimiser: Adam with `--lr` (**1e-4**) by default, or `--optimizer sgd --lr ε`,
  the plain Reptile update `θ ← θ + ε (mean_s φ_K,s − θ)`.
- **First order**: no query set, no back-propagation through the inner loop. Memory does not grow with K, so long inner
  loops are affordable; the cost of an outer step grows linearly with K (about K fine-tuning steps of the meta-batch).
- **K**: K = 1 with SGD is joint fitting of all subjects with one network. From K = 2 on, the update also rewards
  agreement between the gradients of different batches of a subject (fast adaptation). The larger K, the longer the
  fine-tuning horizon θ is trained for. The earlier MAML version (K = 3 SGD steps) gave an init whose advantage over a
  random init was gone after ~1k fine-tuning Adam steps (`~/Documents/results/Gauss_prior/metalearn/search_summary.md`).
- **Forward model**: every voxel is predicted through the point-spread function (`--psf-samples` Monte Carlo samples of
  the slice profile, averaged; see `../README.md`, Data).

Details: `reptile.py` docstring.

## Recipe (shared with `../single_subject`: `../shared/recipe.py`)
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

Here the recipe sets the architecture, so an epoch-0 network (`--save-init`) equals the single-subject baseline's step 0. It also sets the per-subject optimiser, schedule and length of `finetune.py`: Adam with the recipe lr for the training run's compression, warm-up over 0.5 % of `--steps`, cosine decay, 100k steps. Fine-tuning epoch 0 is therefore the single-subject baseline (up to the voxels per step), and every checkpoint is followed for as long. The Reptile inner loop uses the recipe's optimiser and lr (constant, no warm-up); the outer loop (`--lr` 1e-4) has its own settings.

## Files
| file | content |
|---|---|
| `meta_train.py` | **script 1**: meta-training, power-of-2 epoch checkpoints, `last.pt`, validation, volume videos, W&B |
| `finetune.py` | **script 2**: per-subject fine-tuning of every checkpoint on unseen subjects, metrics along steps |
| `reptile.py` | Reptile config / arguments, the batched per-subject optimiser (`SubjectOptimizer`, `fit_step`; shared by the inner loop and `finetune.py`), inner loop, outer step, adaptation (PSF-averaged losses) |
| `models.py` | functional, subject-batched INR (`ModelConfig`, `add_model_args`) |
| `volume_eval.py` | the predict function of one subject's weights, for the shared renderer |
| `common.py` | defaults (output root, precisions without fp16, `--compile off`) |
| `sweep.py` | grid over `meta_train.py` options (+ `finetune.py`) |

The model-agnostic code is in `../shared` (see its `__init__.py`).

## Data
See `../README.md`, Data: `--start-index / --n-subjects` of `train_subjects.txt` (default
all), exactly that many subjects, recorded in `subjects.json` with the three split lists; `finetune.py --split val|test`; SAX crops and sampling regions on the GPU (or `--data-device
cpu`); `--frames ed` (default: end-diastole only) `| all | <stride>`; fixed coordinate scales (x, y / sampling radius, z / 100 mm, t = frame / T);
the PSF forward model (`--psf-samples`, `--psf-inplane-fwhm`, `--psf-thickness-mm`); the long-axis views for
evaluation only (`--la-views`, rendered through their own 6 mm PSF, `--psf-la-thickness-mm`).
- **Validation during meta-training**: `--val-start-index / --val-n-subjects` (default 0: none), a range of
  `val_subjects.txt`, also recorded in `subjects.json`. Every `--eval-every` epochs: θ and the K inner steps from θ on their slices
  minus the `--holdout` hold-outs (default `every2`), PSNR / SSIM of fitted and held-out slices and of their long-axis views.
- **Batches**: `shared.sampler.VoxelSampler` in epoch order (resumable). Each outer step draws `K × --inner-points`
  voxels per subject (each with its PSF samples) and splits them into the K inner batches.

## Architecture, size and initialisation (shared by all pipelines: `../shared/layers.py`, `../shared/sizing.py`)
- **Network**: (x, y, z, t) → (x, y, z, sin 2πt, cos 2πt) → encoding → `--depth` (5) hidden layers of `--width` with
  `--activation` → linear output. Default: **SIREN** (sine, `--omega` 30: the recipe) without encoding.
- **Encodings** replace the inputs (no concatenation): `nerf` sin / cos(2ᵏπp), k < `--n-freqs` (7) per spatial input and
  k < `--n-freqs-time` (4) per time feature (58 dims); `fourier` sin / cos(2π p B), B (5, `--n-features` 256) with
  N(0, `--sigma`² = 4²) spatial and N(0, `--sigma-time`² = 1) time rows, fixed by `--model-seed` (512 dims).
- **Width** (without `--width`): `--param-fraction` (10 %) of a typical subject's voxels -- mean region pixels per
  SAX slice × slices × loaded frames -- at fixed depth; see `../shared/sizing.py`. About 9,300 px/slice and 9 slices
  here: width 44 (8 k params) with the default `--frames ed`, 144 with `--frames 5`, 320 (0.41 M params) with `--frames all`.
- **Initialisation**: biases U(±1/√fan_in); sine: first layer U(±1/fan_in), later layers and the output
  U(±√(6/fan_in)/ω); ReLU-like: He normal N(0, 2/fan_in), output U(±1/√fan_in); tanh: Xavier normal; gauss / softplus:
  U(±1/√fan_in).
- **Optimizer** (`../shared/optim.py`): `--optimizer adam` (default) or `muon`, the hybrid of McGinnis et al. (ICML
  2026, "Optimizing Rank for High-Fidelity INRs", after Jordan et al. 2024): Muon (`torch.optim.Muon`: Nesterov
  momentum `--muon-momentum` 0.95, `--muon-ns-steps` 5 Newton-Schulz steps, no weight decay, `--muon-lr`, per-matrix
  scaling `--muon-scale original|rms`) on the hidden-to-hidden weight matrices, Adam (`--lr`) on everything else (input
  and output matrices, biases, encodings, learned inner learning rates; this is the outer optimizer of theta -- the inner loop stays SGD; `finetune.py --optimizer muon` fits each subject's hidden matrices with a batched Muon). It keeps the hidden layers' stable rank from collapsing; the paper's
  learning-rate picks were e.g. Muon 3e-3 / Adam 1e-3 for SIREN and 0.1 / 1e-2 for ReLU + Fourier features. Needs
  depth >= 2.
- **Results layout**: `<out-root>/compr_<c>/<run-name>/`, out-root `~/Documents/results/Gauss_prior/<pipeline>` (or
  `$UKBB_OUT_ROOT/<pipeline>`), c = `--param-fraction` in % (with an explicit `--width` the realised %), run-name the
  start time `YY.MM.DD-HH.MM.SS.mmm` unless given. `--resume --run-name X` and `finetune.py --train-run <out-root>/X`
  find X under any `compr_*` folder. Inside a run, everything subject-specific goes to `<subject ID>/` (a
  single-subject run's checkpoints and logs; videos, stills, NIfTI predictions, previews; fine-tuning: each
  subject's fitted code / weights and metrics in `<finetune>/<subject>/epoch_<e>/`); config, subjects, shared
  checkpoints, aggregate logs and `learning_curves.png` (redrawn at every evaluation) stay at the top.

## Usage
On the cluster: `../slurm/metalearn.sh` and `../slurm/finetune.sh` (see `../slurm/README.md`).
```
python metalearn/meta_train.py --data-dir DIR --n-subjects 100 --val-n-subjects 16 --param-fraction 0.1 --inner-steps 32 --lr 1e-4 --epochs 1100
python metalearn/finetune.py --train-run <out-root>/<run-name> --split val --start-index 16 --n-subjects 20 [--ckpts 0,64,1024] [--steps 5000] [--holdout every2] [--watch]
python metalearn/sweep.py --grid inner-steps=8,32,128 lr=3e-5,1e-4,3e-4 --finetune "--split val --n-subjects 20 --ckpts 0,1024" -- --data-dir DIR --n-subjects 100 --epochs 1100
```

## Outputs
**`meta_train.py`** (`<out-root>/compr_<c>/<run-name>/`, see the results layout above):
- `config.json` (all options; the resolved precision, coordinate scales and PSF; `hardware`) and `subjects.json`;
  `hardware.json`: the GPU / node of every (re)start (`../../cardiac_eval/README.md`, Hardware and fit times).
  The single-subject-loop fine-tunes (`../slurm/finetune_single.sh`) write one per subject; the study's run on any
  GPU, their fit times are mapped to the A40 SIREN val run's in the figures.
- `log_train.csv`, per epoch: mean ± std over outer steps of the batch PSNR at θ (`psnr_theta`, the first inner step) and before the last inner step (`psnr_inner_last`), the pseudo-gradient norm; learning rate; throughput.
- `log_val.csv`, every `--eval-every` epochs (with validation subjects): PSNR/SSIM of fitted and held-out slices and of the LA views (`psnr_la`, per view `psnr_la_2ch` ...) at θ and after K steps.
- `log_volume.csv` and `videos/` (ground truth | θ | after K steps, SAX and LA, videos and PNG stills, also on W&B; `--video-split train|val`); `--save-nifti true` (default **false** in training): `predictions/`.
- `checkpoints/epoch_<e>.pt` (0, 2, 4, …, 1024) and `last.pt`.
- `wandb/` and `DONE`.

**`finetune.py`** (`<train-run>/finetune_<split>_s<start>_n<n>_ho-<holdout>/`, or `--name`):
- `subjects.json`, `config.json`; per checkpoint, `epoch_<e>/` holds `step_<m>.pt` (per-subject weights), `metrics.csv`, `metrics_subjects.csv` and `DONE`. Defaults: `--steps` 5k (the recipe), evaluations at step 0 (θ itself), at the log-spaced `--eval-steps` (1, 3, 10, 30, …, 30k and K), every `--save-every` (5000) steps and at the end -- dense early, to see how long the prior's advantage lasts. Each evaluation saves the weights; for many subjects / checkpoints, shorten with `--steps`, `--ckpts`, `--eval-steps`.
- At the last fitting step of each checkpoint: `<subject>/epoch_<e>/videos/` (SAX, LA and in-between-plane stills for ED-only runs, videos for cine; every subject, `--video-subjects -1`) and `.../predictions/` (NIfTI renderings of every subject; `--save-nifti`, default **true** in evaluation).
- W&B: one run per fine-tuning run, in the training run's group (`<baseline>/compr_<c>/<run>`), tagged `finetune`, the split and `images`; per checkpoint, at the last fitting step, against the training epoch: `eval/*` (mean over the subjects, FID / KID pooled, `eval/<metric>_std` the std over the subjects) and every subject's stills / videos (`image/<subject>`, `image_la/...`, `image_interp/...`) plus the fine-tuning curves (`curves/finetune`). Its id is kept in `wandb_id.txt`, so a rerun or `--watch` continues it.
- Top level: `metrics.csv` and `<metric>_grid.csv` (meta epoch × fine-tune step).
- Metrics come from `shared.evaluation`: `psnr`, `ssim`, `psnr_holdout`, `ssim_holdout`, `psnr_la`, `ssim_la` (long-axis views, never fitted), and `fid_/kid_` for `recon`, `holdout`, `interp` and `la` (the LA views together, against the real LA views). All are computed over the sampling region only.
- `--subjects-per-batch` > 0 fits a subset of subjects per step. `SubjectOptimizer` updates only those subjects' weights and Adam states.
- `--eval-only` re-evaluates saved weights; `--watch` follows a running `meta_train.py`.

## Performance
- **Batching**: subjects run in parallel as batched weights (`baddbmm`) and per-subject optimiser states (`SubjectOptimizer`) in the inner loop, validation and fine-tuning.
- **Data**: on the GPU by default; `--data-device cpu` keeps it in pinned RAM with a prefetch thread.
- **Precision**: `--precision auto` uses bf16 for relu-like activations and fp32 for sine/gauss. Encodings, the output layer and the loss are always fp32. No fp16, because the per-subject gradients would need loss scaling.
- **Memory**: one inner step at a time (meta-batch × `--inner-points` × PSF samples network points), independent of K; the outer batch holds K × `--inner-points` voxels per subject.
- **Cost**: an outer step is about K fine-tuning steps of the meta-batch. Defaults (K 32, 8 subjects x 1024 voxels x 16 PSF samples) on the local RTX 5070 laptop: 3.2 outer steps/s at 10 %, 1.5 at 50 % (~100 / ~50 inner steps/s), under 1 GB of GPU memory; 100 training subjects = 13 outer steps per epoch. Shorten with `--epochs`, `--inner-steps`, `--inner-points`.
- **`--compile`**: default off, untested here.
