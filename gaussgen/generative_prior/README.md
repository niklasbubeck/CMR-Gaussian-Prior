# `generative_prior` — Free-Range Gaussians

Implementation of *Free-Range Gaussians: Non-Grid-Aligned Generative 3D Gaussian
Reconstruction* (Shabanov et al., arXiv:2604.04874v1), written from the paper —
there is no official code release.

**The core is faithful to the paper** (model/, flow/, training/, rendering/): parameterisation,
DINOv2 + Plücker conditioning and photometric supervision as published, and it imports nothing from
`gaussian_splatting`. The cardiac adaptation (12 channels with a scalar intensity, MR slice conditioning, the slice
renderer) lives in `cardiac/` on top of it.

## What you run

```bash
python -m gaussgen.generative_prior.scripts.selftest        # 36 structural self-checks
python -m gaussgen.generative_prior.scripts.train_cardiac   # the cardiac PoC
python -m gaussgen.generative_prior.scripts.evaluate        # sample a checkpoint
python -m gaussgen.generative_prior.scripts.diagnose        # is the conditioning used?
```

## Layout

Grouped by role, mirroring `gaussian_splatting`. Everything outside `cardiac/`
is faithful to the paper.

```
scripts/     train_cardiac.py  selftest.py

model/       config.py       every hyperparameter, tagged with its section
             layers.py       RMSNorm, QK-normed attention, AdaLN, GEGLU   §3.4
             dit.py          the denoiser                                 §3.4
             conditioning.py DINOv2 + pos-embed + RGB + Plücker tokens     §3.4

flow/        matching.py     probability path, losses, Euler sampler  §3.1/3.3/3.6
                             + the prior of the centres and the noise-target pairing (not in the paper)
             guidance.py     CFG + photometric gradient guidance          §3.3

rendering/   rasteriser.py   3DGS rasteriser interface (needs `gsplat`)  §3.3/3.6

training/    loop.py         training loop                                §3.5

cardiac/     the adaptation -- the only part not faithful to the paper
             data_lmdb.py    LMDB targets + SAX images + slice geometry (the training dataset)
             data.py         the early dense-volume dataset
             conditioning.py patch stem / DINOv2 slice tokens with per-pixel geometry
             slice_render.py differentiable slice renderer: R_Seen / R_Held, gradient channels, guidance, PSF
             phase.py        phase tags of targets and images (refuses a mismatch)
             data_world.py   the world-space dataset: Cholesky Gaussian fits + the SAX stacks they were fit to
             probe_world.py  evaluation on the world-space data with the shared conventions (cardiac_eval)
             soft_box.py     the data-driven prior of the centres (--prior-xyz statistics)
             trajectories.py movement of the centres: training pairs, sampler paths (figures, logged per probe)
             probe.py        legacy (LMDB data): in-training probes (keep-k, whole-image metrics, PSF-aware)
             lax_views.py    LAX planes for the LAX probe
             uncertainty.py  per-voxel spread over samples
             rendering.py  logging.py  blocks.py
```

The dependency runs one way: `cardiac/` imports the core, never the reverse.
That is what keeps the 36 self-checks meaningful -- they validate the paper
independently of any cardiac assumption, so an implementation bug is
distinguishable from an adaptation bug.

## Evaluation and logging: the repository's conventions (`cardiac_eval/README.md`)

On the world-space data the prior is scored exactly like the INR baselines and the Gaussian fits
(`cardiac/probe_world.py`, in training; `scripts/eval/heldout_world.py`, afterwards):

* **Protocol**: a hold-out split of the SAX stack, default `every2` -- every other slice is held out, so each
  held-out slice has acquired neighbours and a ground truth (`--probe-holdout` / `--holdout`; `stride<K>` keeps 1 slice in every K, the leftover slices
  split over both ends of the stack; `keep<N>` is the older keep-k; `cardiac_eval/holdout.py`). The prior is conditioned on the kept slices; one sample, fixed seed.
* **Rendering**: the fitter's forward model, one implementation
  (`gaussian_splatting_chol/implemented/render.py`): partition of unity over the 32 nearest Gaussians, every plane
  through its own slice-profile PSF (SAX 8 mm, long-axis views 6 mm, one pixel in-plane).
* **Metrics** (`cardiac_eval.evaluation.Evaluator`): intensities in [0, 1]; PSNR over the sampling region only;
  SSIM, LPIPS, FID / KID on whole images black outside it. `psnr` / `ssim` = the conditioning slices, `*_holdout` =
  the held-out ones (val `psnr_holdout` selects `best.pt`), `*_holdout_linear` = linear interpolation, `*_la` = the long-axis views, `target_*` = the
  subject's target fit (the ceiling), `psnr_vs_target` = sample vs target render.
* **Images**: the labelled montages of `cardiac_eval.images` (GT | prior | target fit, PSNR burnt in, held-out
  slices marked; SAX, long-axis views, planes halfway between slices).
* **W&B**: project `GaussPriors`, job type and first tag `generative_prior`, group = the experiment
  `generative_prior/<target dataset>/<run folder>` (like `metalearn/compr_<c>/<run>`); training runs are tagged
  `train`, evaluations of a checkpoint `eval`, in the same group. `--wandb online|offline|disabled`.
* **PSF**: on by default in the photometric terms of training and sampling on the world-space data
  (`--no-render-psf` turns it off; see the note at `--render-psf` in `scripts/train_cardiac.py`). Before
  2026-11-10 it was off unless `--render-psf` was passed.
* **Hardware**: every launch of `scripts/train_cardiac.py` appends its GPU, host, SLURM job, start step and
  GPU count to `<out>/hardware.json` (`cardiac_eval/hardware.py`, as the baselines do since 2026-11-19); a fresh
  start replaces the file. The sampling-time scripts do not record it yet.

## The prior of the Gaussian centres and the noise-target pairing

Flow matching trains on pairs: a draw from the prior (the noise end, t = 0) and a subject's fitted Gaussians (the
target, t = 1), blended as `z_t = (1 - t) noise + t target`; the sampler starts from a prior draw and integrates to
t = 1. Two options decide where the centres (x, y, z) start and which noise row each Gaussian is paired with. Both are
off the paper; `--prior-xyz gaussian --noise-coupling independent --noise-scale-xyz 1` is the paper. Everything is in
the normalised space the prior works in (per channel: minus the training fits' mean, divided by their std).

### `--prior-xyz gaussian | statistics` (default `gaussian`)

| | centres at t = 0 | the other 7 channels |
|---|---|---|
| `gaussian` | N(0, sigma^2), sigma = `--noise-scale-xyz` (1 = the paper) | N(0, 1) |
| `statistics` | the fitted **soft box** of the training centres, U(-h, h) + N(0, s^2) per axis, alone (no added noise; `--noise-scale-xyz` does not apply) | N(0, 1) |

The prior applies to training (the noise end of every pair) **and** to sampling (the start), so a model is sampled from
the distribution it was trained on. The soft box is fitted when a run starts (`cardiac/soft_box.py`: minimum 1-D
Wasserstein-1 distance to the training centres; one (h, s) shared by x and y, one for z) and stored in the checkpoint
(`cfg.prior_xyz`, `prior_box_h`, `prior_box_s`). A checkpoint without the field reads as `gaussian`, and a resumed run
keeps its own prior (and its own pairing and `--noise-scale-xyz`: changed defaults never switch a running run).

Why a soft box: the fitted centres are not Gaussian. x and y are bell-shaped but flat-topped with no tails beyond
about +-2 std; z is almost a flat block. PoU fits, K = 1024, 1000 training subjects (grey: the data, i.e. where the
Gaussians must end; lines: the priors, i.e. where they start):

![priors against the data, PoU K = 1024](docs/priors_pou_k1024.png)

| prior (W1 distance to the data, in data stds; lower = closer) | x | y | z | centre radius |
|---|---|---|---|---|
| `statistics` (soft box: +-1.46 std, softness 0.56 in x / y; +-1.68, 0.22 in z) | 0.027 | 0.038 | 0.005 | 0.057 |
| best-fit Gaussian (sigma 1.07 - 1.09) | 0.060 | 0.061 | 0.123 | 0.167 |
| `gaussian`, sigma 1 | 0.075 | 0.080 | 0.135 | 0.171 |
| `gaussian`, sigma 0.33 | 0.569 | 0.567 | 0.597 | 1.128 |

Tuning a Gaussian's width gains almost nothing (the best sigma is ~1.08): the mismatch is the shape. The additive
fits give the same picture (radius: 0.054 / 0.157 / 0.161 / 1.124). The other channels are close enough to N(0, 1)
for both priors to keep it (exceptions: the PoU intensity is bimodal, the third diagonal skewed):

![models of the data distribution, PoU K = 1024](docs/data_model_pou_k1024.png)


**Do not change the prior at inference only.** A model must be sampled from the prior it was trained with: starting
checkpoints trained with `gaussian` from a soft box plus their own noise cost 1.4 - 1.8 dB held-out PSNR at sigma 1 and
4 - 6 dB at sigma 0.33 (K = 1024, model S, 50 val subjects). `scripts/eval/heldout_world.py --prior-xyz` exists for
this kind of test; without it every evaluation uses the checkpoint's own prior.

### `--noise-coupling ot_xyz | ot_all | independent` (default `ot_xyz`)

Which noise row each Gaussian is paired with in training. `independent` (the paper) pairs row i with Gaussian i, i.e.
at random: a centre then travels a median of 89 mm from its noise point to its target (K = 256), paths cross, and the
sampler first contracts the cloud and then fans it out again (path / net displacement 1.9).

`ot_xyz` reorders the noise rows by the optimal one-to-one assignment on the squared centre distance in mm (`ot_all`:
on all normalised channels). The noise *set* is unchanged -- it is the same draw, permuted -- so the sampler's start
is the same distribution and nothing changes at inference. Measured at K = 256 (1000 subjects):

| pairing | median travel | 90th pct | 99th pct | sampler path / net (7.5k-step model) |
|---|---|---|---|---|
| `independent` | 89 mm | 146 mm | 195 mm | 46 mm / 1.88 |
| `ot_xyz` | 21 mm | 37 mm | 59 mm | 13 mm / 1.05 |
| `ot_all` | 47 mm | 79 mm | 111 mm | 23 mm / 1.11 |

How it is computed and what it guarantees: per subject a K x K cost table (squared distance between every target
centre and every noise centre, the axes weighted by their std so the cost is isotropic in mm) is solved exactly with
`scipy.optimize.linear_sum_assignment`. That minimises the **sum** of squared distances, not the single longest pair;
the square penalises long pairs (one 60 mm pair costs as much as nine 20 mm pairs), so the tail shrinks with the
median, but pairs forced by the layout remain. ~21 mm is the floor for two random 256-point clouds (their point
spacing; it shrinks with K roughly as K^(-1/3)).

How it is made fast: the solver is serial (86 ms per subject at K = 1024), so the assignments run in a pool of
spawned processes (`--coupling-workers`, default min(batch size, CPUs / 2, 8): 24 ms per subject with 8), and each
batch's pairing is submitted while the previous batch trains (`flow/matching.py`: `PairedNoise`, `paired_ahead`), so
it overlaps with the GPU work. The result is identical to the serial one. K = 4096 (3.2 s per exact assignment) would
need an approximate solver.

### Usage

```bash
# the defaults: Gaussian prior, optimal pairing on the centres
python -m gaussgen.generative_prior.scripts.train_cardiac ...
# optimal pairing with the statistics prior
python -m gaussgen.generative_prior.scripts.train_cardiac ... --prior-xyz statistics
# the paper's prior and pairing; a narrower Gaussian start
python -m gaussgen.generative_prior.scripts.train_cardiac ... --noise-coupling independent
python -m gaussgen.generative_prior.scripts.train_cardiac ... --noise-coupling independent --noise-scale-xyz 0.33
```

Every run logs what its pairs look like: `pairs/travel_median_mm` and `figures/training_pairs.png` at the start, and
at every probe the sampler's centre paths (`traj/*`, `figures/step<N>/traj_*`; `cardiac/trajectories.py`).

Results so far (single runs, short training; treat as preliminary): K = 256, model XS, 7.5k steps, 32 val subjects,
held-out PSNR -- `independent` sigma 1: 15.91, sigma 0.5: 16.40, sigma 0.25: 16.27, sigma 0.1: 15.92; `ot_xyz`: 16.11
(best LPIPS); `ot_all`: 15.88. The K = 1024 comparisons (sigma 1 vs 0.33, `ot_xyz` with either prior) run on selene:
`slurm/train_world.sh`.

## Data loading on the world-space data: cache, retries, restart (2026-11-22)

On 2026-11-22 two K 1024 runs died after 7.7 h in the same second on a transient read error of the shared
filesystem (the files read fine minutes later). The old loader re-read subjects all through training: each worker
cached 128 of 1000 subjects, and every load decompressed the whole 50-frame cine for one frame. Since then
(`cardiac/data_world.py`, `scripts/train_cardiac.py`, `slurm/train_world.sh`):

* **Compact subjects.** A subject is held as its fitted frame (uint8), region mask, affine and target parameters:
  ~0.25 MB (110 × 110 × 9, K 1024) instead of 3.6 MB. The 7-channel per-pixel geometry (83 % of a decoded subject)
  is no longer stored; `geometry_at` computes it from the affine for the sampled slices at the output size.
* **`--data-cache auto`** (default; `lazy` = the old per-worker LRU): at start, every training subject goes into RAM
  if the estimate fits the job's free RAM minus `--ram-margin-gb` (8); after `--vram-cache-after` (20) steps the
  measured training peak decides how many subjects move to VRAM (total − peak − `--vram-margin-gb`): all if they
  fit, else the first ones, the rest stays in RAM. Batches are then built on the GPU, with no reads from the shared
  filesystem.
* **Read retries.** Every file read retries with backoff (~2 min in all).
* **GPU keep-alive.** During the preload a background thread keeps the GPU ~30 % busy (`gpu_busy`): the cluster ends
  jobs whose GPU idles for 20–40 min.
* **Automatic restart.** `train_world.sh` restarts a failed launch up to `MAX_RESTARTS` (3) times after
  `RESTART_WAIT` (120 s); `--resume auto` continues from `checkpoint.pt` (at most `--ckpt-every` steps repeated).

**Checks.** Against the old dataset on 60 training subjects (same seed): slices, region, targets and held-out views
identical; geometry within 4.8e-7 (float32 rounding); `conditioning()` (the evaluation scripts) identical.

**Findings** (1k cohort, K 1024, model S, batch 16 × accum 4, one A40):

| | |
|---|---|
| cache size | 1000 subjects = 0.25 GB; RAM preload 5–7 s |
| VRAM | training peak 12.9 of 44.7 GB; all 1000 subjects in VRAM |
| speed, cached PoU runs | 0.236 / 0.247 steps/s (base / sxyz0.33; 17 log lines each, steps 4400–10800) |
| speed, the same runs before (old loader) | 0.203 / 0.204 steps/s → **+16 % / +22 %** |
| speed, additive runs on the old loader (same nodes, same hours) | 0.181 / 0.192 steps/s → cached PoU **+28 % / +27 %** (mixes caching with the render mode) |

Caveats: the before / after PoU comparison is on different nodes and neighbours; with a cohort only partly in VRAM,
batches are built in the main process and the RAM part runs at ~63 samples/s on one CPU thread, which may limit
training (not yet measured). The older data paths (`CardiacSparseDataset`, LMDB) are unchanged.

## Deviations from the paper

**`t_max = 0.99` on timestep sampling.** Substituting the interpolant into the
paper's loss collapses it exactly to

```
L_FM = ||ẑ₁ − z₁||² / (1 − t)²
```

so the flow-matching loss under x-prediction *is* an x-prediction MSE weighted
by a factor that diverges as t → 1. Verified numerically: at t = 0.9999 the loss
is 10⁸× the plain MSE, and training diverges. Capping at 0.99 bounds it at 10⁴,
survivable with the gradient clipping in `train.py`. The paper does not discuss
this.

**Three inferred values**, marked `INFERRED` in `config.py`: FFN expansion ratio
(4×, standard DiT), AdamW weight decay (0.01), CFG scale (the paper requires
only `s > 1`).

**Timestep schedule.** §3.5 says "a cosine schedule", citing Nichol & Dhariwal —
which defines a cosine *noise* schedule for DDPM, not a sampling density for
flow matching. We use `t = 1 − cos(πu/2)`.

## Not implemented

- **The rasteriser.** `gsplat` is not installed here; `render.py` wraps it and
  raises actionably. Without it the rendering loss and photometric gradient
  guidance are unavailable — Table 3 measures those at −1.83 dB and −0.40 dB, so
  they are not optional for real training.
- **Objaverse loading** and the 40-view render pipeline (140K objects,
  reconstructed with 3DGS-MCMC).

## The three ideas worth holding on to

1. **Correspondence by construction.** Flow matching interpolates between a
   *specific* ground-truth set and noise with the ordering kept fixed, so
   permutation-invariant losses (Chamfer, EMD) are never needed. That is what
   frees the Gaussians from any pixel or voxel grid.
2. **Two token streams, opposite requirements.** Image tokens get Plücker rays
   and positional embeddings because their order is meaningful. Gaussian tokens
   get no positional encoding at all, because theirs is not.
