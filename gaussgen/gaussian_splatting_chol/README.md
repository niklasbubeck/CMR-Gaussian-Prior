# `gaussian_splatting_chol` — the Cholesky Gaussian fitter

The Gaussian representation of a SAX stack: N anisotropic 3D Gaussians, each a mean (3), the Cholesky factor of
its precision `P = L L^T` (3 diagonal + 3 off-diagonal entries) and an intensity (10 parameters, no opacity). It is
the fitter of the world-space dataset the generative prior trains on (`scripts/data/build_gaussian_dataset.py`).
The older quaternion / log-scale fitter of `gaussgen/gaussian_splatting/` is legacy and untouched.

```
original_gaussian_fitting_code/   the original code (gaussian-segmentation), unmodified; imported as `gaussian_fitting`
implemented/
  field.py       SAXGaussianIntensityField: the original field + world coordinates (mm, through the stack's affine),
                 the analytic slice-profile PSF (use_psf), the render mode (additive / partition of unity),
                 render_points (legacy evaluation: the k nearest Gaussians at any world points)
  train.py       fit_stack / TrainConfig: the original train() loop on one stack (lines marked CHANGED / ADDED)
  train_splat.py fit_stack / SplatConfig: the same field trained from whole SAX slices per step, every Gaussian
                 splatted onto them (exact 2D footprints through the PSF, no K-nearest truncation); fit.py
                 --trainer splat
  plane_splat.py the footprint maths of splatting onto a plane, shared by train_splat.py and render.py
  knn_torch.py   exact torch kNN with the FAISS indexes' interface (the fallback without GPU FAISS)
  render.py      the render callback of the shared evaluation (cardiac_eval): every Gaussian splatted onto each
                 plane (default) or the legacy k nearest per pixel; GaussianSet (dataset targets / samples of the
                 prior as a renderable field)
  ellipses.py    the Gaussians' positions and widths: each Gaussian's footprint on a plane (centre + 1 sigma ellipse,
                 as the plane sees it through its PSF) over the rendering -- SAX slices, planes between them, LA views
  fit.py         fit and evaluate a cohort with the repository's conventions
  reevaluate.py  re-evaluate finished fit.py runs from their gaussians.npz with the current renderer (no refit;
                 the former files kept as *_knn256)
```

## Conventions (shared with the INR baselines: `cardiac_eval/README.md`)

* **Data**: the preprocessed SAX stack (`SAX.nii.gz`, uint8 / 255 in [0, 1]), its sampling region
  (`SAX_region.nii.gz`: only these voxels are fitted and scored), world coordinates through the file's affine.
* **PSF** (`TrainConfig.use_psf`, `--psf on|off`, **on by default**; off only for debugging / ablations): the slice
  profile of `cardiac_eval.psf` -- Gaussian, FWHM one pixel in-plane and the slice thickness (SAX 8 mm, long-axis
  views 6 mm) along the plane normal. Applied **analytically**, not by Monte Carlo sampling: a Gaussian seen through
  a Gaussian PSF is the Gaussian with covariance `Sigma + C` and amplitude `sqrt(det Sigma / det(Sigma + C))`
  (`PSF.covariance_mm` gives `C` for any plane). On the regular UKBB stacks it equals the legacy
  `gaussian_splatting/model/psf.py` covariance to 1e-6.
* **Render mode** (`TrainConfig.additive`, `--render pou|additive`): `pou`, partition of unity -- each point the
  normalised mixture of the Gaussians (the original; the voxel trainer sums each voxel's K nearest, the splat trainer
  and the evaluation all of them) -- or `additive`, their plain sum.
* **Initialisation** (`TrainConfig.init`, `--init image|random`, default `image`): `image` initialises from the
  image, by the render mode -- `pou`, the original (seeds by gradient and intensity, each intensity the image value at
  its centre), or for `additive` (`field.initialize_parameters_additive`) seeds only where the image is bright -- dark
  voxels need no Gaussians in a plain sum -- and the amplitudes solved for that sum (non-negative least squares,
  `--additive-init-iters`). `random` (`field.initialize_parameters_random`): means uniform over the sampling region's
  volume (a region voxel plus a uniform offset within its cell, also between slices), isotropic with sigma =
  `random_init_scale` (0.5) x the original's neighbour distance, optional random off-diagonal Cholesky entries
  (`random_init_offdiag`, 0), intensities uniform in the image's range (for `additive` divided by the mean summed
  weight of the geometry, `random_init_norm`). Defaults from a local search (2026-11-17, 1024 Gaussians, 5 val
  subjects, no hold-out, 10k steps): sigma x0.5 best of 0.25-4; off-diagonal 0.1-1 no gain; still ~0.7-0.9 dB below
  `image` (PoU 32.09 vs 32.94 dB, additive 31.13 vs 31.81 dB). Runs get the suffix `_randinit` (config folder, W&B name; the slurm
  script writes to `gauss_<method>_randinit/`). Legacy configs: `auto` = `image`, `pou` / `additive` as named.
* **Region penalty** (`--region-reg W`, `--region-margin-mm M`): `W x mean relu(d - M)^2` over the Gaussians, `d`
  the exact distance (mm) of a mean from the nearest fitted voxel, `M` by default half the slice spacing (between two
  slices is free). The fit reports how many Gaussians end beyond `M`.
* **Learning rates** (`--lr-scale`, `--lr-final-factor`, `--scheduler`, `--warmup-steps`): one lr per parameter
  group, exponential (geometric) decay to 1 % of its start (the default of every method since 2026-11-14; `--scheduler
  cosine | linear | constant` as options).
* **Metrics and images**: `fit.py` evaluates through `cardiac_eval.evaluation.Evaluator` and `cardiac_eval.volume`
  with `render.py` -- PSNR over the region only; SSIM, LPIPS, FID / KID on whole images black outside it; held-out
  slices (`--holdout every2`, `stride<K>`, `keep<N>`) next to the linear-interpolation reference; the long-axis views; labelled montages
  (GT | GS, PSNR burnt in); W&B runs named like the INR baselines', for the first `--wandb-subjects` (default 10) subjects of a run only. `fit_stack`'s own PSNR uses data range 1 too.
* **Evaluation renderer** (`--eval-render splat|knn`, `render.renderer(method=...)`): `splat`, the default since
  2026-11-15 -- every Gaussian splatted onto each evaluation plane (SAX slices, planes between them, long-axis views)
  through that plane's PSF and summed at its pixels: `plane_splat.py`, the same code as the slice-splatting trainer,
  so a fit is scored with the forward model it was trained with. `knn` is LEGACY: each pixel from its `--eval-k`
  (default 2048, formerly `K` = 32 / 256) nearest Gaussians by centre distance. The truncation under-reported dense
  fits: 4096 additive Gaussians lost ~6 dB (8.7 dB at stride 4) of in-slice PSNR at k = 256, 12 % fits up to 1.8 dB
  with hold-out; held-out and long-axis PSNR changed < 0.2 dB. Results before 2026-11-15 (the compression study's
  first runs, training-set `meta.json` without `metrics.renderer`) carry it; their `gaussians.npz` are unaffected.
* **Hardware** (since 2026-11-19; `cardiac_eval/README.md`, Hardware and fit times): `config.json` records the GPU,
  host and SLURM job / node of the run (`hardware`), and every subject folder gets a `hardware.json` (rewritten when
  the subject restarts). Fit times are A40 times only where it says A40 -- the compression-study jobs request the A40
  (`--gres=gpu:a40:1`); off-A40 Gaussian fits would be mapped to their A40 val run's per-step time in the figures
  (`TIME_REFERENCE` in `scripts/analysis/plot_cohort_vs_single.py`). Fits before 2026-11-19 were backfilled from
  `sacct` (all on the A40).

## Running

```bash
python -m gaussgen.gaussian_splatting_chol.implemented.fit --data-dir <worldspace_preprocess/sa_la_lowmotion400> \
    --split val --n-subjects 100 --num-gaussians 4096 --steps 3000 --render pou --psf on [--holdout every2|stride3] \
    [--wandb online] [--out-root DIR] [--run-name NAME]
```

Output: `<out-root>/k<N>_<pou|additive>_<psf|nopsf>_ho-<holdout>/<run>/` (`--holdout`, default `none`: `ho-none`,
`ho-every2`, `ho-stride3`, ...; `cardiac_eval/holdout.py`) with the cohort statistics (`metrics.csv`,
`cohort_summary.csv`, `learning_curves.png`) and per subject `log_eval.csv`, `log_train.csv`, `videos/`
(`step<N>.png`, `_la.png`, `_interp.png`: the montages; `step<N>_ellipses.png`, `_la_ellipses.png`,
`_interp_ellipses.png`: the Gaussian footprints, `--ellipses ends|all|none`, default the first and last step).

Speed: the fitter uses GPU FAISS neighbour indexes and `torch.compile`. GPU FAISS comes from conda-forge on Linux
and Windows (`conda install -c conda-forge faiss-gpu`; pip only has CPU wheels): on the Windows `ukbb` env it is the
CUDA 13.0 build `faiss 1.14.3 py311cuda130`, installed with `--no-deps` next to pip's torch / numpy. Without GPU
FAISS the fitter falls back to exact torch kNN; without Triton it runs uncompiled (`--compile auto`). Both fallbacks
give the same model (smoke test: within 0.01 dB of the GPU-FAISS fit), only slower for large N.

## Step cost (2026-11-13)

A training step is launch- and synchronisation-bound, not compute-bound: at the INR baselines' 4096 voxels per step
about 2 ms of a ~13 ms step (RTX 5070 laptop, eager) is the actual work, 0.45 ms per extra 1000 voxels; a SIREN step
of 4096 voxels x 16 PSF samples is ~6.4 ms on the same GPU. Done (`implemented/`):

* PSF in closed form (`field.psf_observed`, float64): triangular inverse of L, Sigma' = Sigma + C inverted by its
  adjugate, det P = prod(diag L)^2 -- no `torch.linalg.inv` / `det` (their error checks synchronise), and more
  accurate than the former fp32 linalg version (1e-7 vs up to 5e-4 relative error for realistic shapes)
* L built with one `stack` (no `tril_indices` created on the CPU and copied every call); the step's precision is
  computed once in the forward pass (`field.last_precision`) and reused by the anisotropy penalty
* anisotropy penalty: `eigvalsh` eager (fewest kernels), the closed-form eigenvalues of `train.sym3_extreme_eigs`
  (sync-free, ~60 elementwise ops that fuse) when compiled -- eager, the closed form doubled the kernels per step
* sampling with `torch.randint` instead of a full `randperm` of every fitted voxel per step
* fused Adam (one kernel for all groups; no GradScaler `.item()` synchronisation)
* progress lines every `--print-every` steps (default 100, was 10; each one synchronises), 0 = none
* result: ~2 synchronisations per step instead of 11-13, ~460 kernel-launching ops instead of ~474
* compiled (`--compile auto`: with Triton): the forward pass, the closed-form PSF (`TrainConfig.compile_psf`, default
  on) and the closed-form anisotropy penalty (`aniso_method` auto -> closed) are traced. Windows: `triton-windows`
  3.6 (matching torch 2.11) in the `gs` conda env makes this work locally. Per step at 4096 voxels (shared GPU, same
  conditions): eager 16.6-19.1 ms, compiled forward only 13.8-14.5, + compiled penalty 11.0-11.4, + compiled PSF
  5.4-6.4 ms (PSNR unchanged; mixed precision 7.8 ms, slower); a SIREN step is ~7.2 ms (36 s / 5000 steps)
* one CUDA graph per step (`TrainConfig.cuda_graph`, auto: on with CUDA and `amp` off): the step is a function of
  fixed tensors (`step_body`: sampling, forward, loss, penalties), captured with backward and a capturable fused Adam
  after 3 eager warm-up steps and replayed (one launch per step); learning rates are device tensors the scheduler
  fills in place; the neighbour cache and the region cache are refreshed in place every 50 steps outside the graph;
  evaluations run eagerly in between. Needs the closed-form anisotropy eigenvalues (`eigvalsh` synchronises).
  Clean GPU, 3 repeats, PoU, 1024 Gaussians, 4096 voxels per step, per step:

  | variant | ms / step |
  |---|---|
  | `ukbb` eager, no graph | 11.2-12.5 |
  | `ukbb` / `gs` eager + graph | 3.4 |
  | `gs` compiled, no graph | 4.9-5.4 |
  | `gs` compiled + graph | 2.4-2.6 |

  PSNR unchanged (31.0-31.1 dB after 3300 steps in every variant; additive 29.3 vs 29.5 dB, 8.5 vs 21.5 s). `amp`
  is off by default since 2026-11-13 (on, the GradScaler rules the graph out).

Open (ideas, not done):

1. **Mixed precision**: off by default since 2026-11-13 (user decision; on the laptop it cost ~1.8 ms per step, gained
   nothing in PSNR and rules out the CUDA graph); not timed on the A40 (user: no cluster check).
2. **Compile the whole step**: forward, PSF and penalty are compiled and the whole step is one CUDA graph (done,
   above; untested on the cluster's Linux / torch build -- check in the smoke job).
3. **CUDA graphs without Triton**: done (`cuda_graph`, works in the `ukbb` env too).
4. **Neighbour index**: the FAISS rebuild + query of all fitted voxels every 50 steps; measure it, rebuild less often
   once the means settle (late in the cosine schedule).
5. **A fused kernel for the K-neighbour sum** (Triton / CUDA): forward and backward of the gather -> Mahalanobis ->
   exp -> (normalised) sum in one pass instead of materialising (B, K, 3, 3) tensors and scattering the gradients with
   atomics (today ~70 M voxel-Gaussian pairs per second).
6. **Slice-wise splatting**: done as a separate trainer (`train_splat.py`, `fit.py --trainer splat`): each step
   picks SAX slices, splats every Gaussian onto them (A = B^T P' B shared by all SAX planes; centre and peak from
   mu's in-plane coordinates and signed distance to the plane -- the naive (o - mu)^T P' (o - mu) - g^T A^-1 g
   cancels catastrophically in fp32) and sums all Gaussians densely at batch_voxels // n pixels per slice; exact to
   ~1e-6 against a float64 evaluation. 1024 Gaussians, 4096 pixels per step, one subject, 3300 steps, compiled +
   CUDA graph (`gs` env):

   | trainer | slices / step | ms / step | PSNR PoU | PSNR additive |
   |---|---|---|---|---|
   | voxel (K = 32) | - | 2.50 | 31.19 | 29.3-29.5 |
   | splat | 1 / 2 / 4 | 1.4 / 1.5 / 0.9 | 29.90 / 30.73 / 30.93 | 27.60 / 28.77 / 29.25 |
   | splat | 8 / all (10) | 0.9 / 1.0 | 31.15 / 31.16 | 29.60 / 29.82 |

   Default: all fitted slices per step. Uncompiled (`ukbb`, no Triton) it is slower than the voxel trainer (~5.8 vs
   3.4 ms per step with the graph): the dense (slices, pixels, Gaussians) intermediates need fusion. Not tiled: at
   1024-4096 Gaussians the dense sum is cheap; `splat_topk` (each slice's k strongest Gaussians by peak) is wrong
   (drops broad low-peak Gaussians: errors 0.1-1.8) -- a distance / tile criterion would be needed for culling.
8. **TF32 in the whole Gaussian code**: `gaussian_fitting.train` sets `torch.set_float32_matmul_precision('high')`
   on import, so every fp32 `@` / einsum of the process runs in TF32 (~1e-3 relative): voxel / pixel world
   coordinates (`@ affine[:3, :3].T`, ~0.05-0.1 mm at ~100 mm) and the voxel trainer's Mahalanobis einsum are
   affected (the splat avoids it with elementwise contractions). Fix: 'highest' for coordinates or everywhere.
7. **Windows**: done in the `gs` env (`pip install "triton-windows>=3.6,<3.7"` + `torch_geometric`); the `ukbb`
   env has no Triton and runs eagerly.

## Splat vs voxel / KNN trainer speed (2026-11-19)

![Splat vs voxel / KNN step time](docs/splat_vs_knn_speed.png)

Steady-state ms per optimisation step of the two trainers (`fit.py --trainer splat | voxel`; voxel with the
structured-Voronoi GPU FAISS index) over Gaussians N x points per step P (`batch_voxels`, set equal for both): one val
subject, PoU, PSF on, the cluster's region / anisotropy priors, compiled + CUDA graph (`gs` env), RTX 5070
Laptop; timed between steps 250 and 1000, i.e. after compile, graph capture and set-up (KNN index rebuilds included).
Speed-up = KNN time / splat time (> 1: splat faster):

| P \ N | 256 (3 %) | 512 | 1024 (12 %) | 2048 | 4096 (50 %) | 8192 | break-even N |
|---|---|---|---|---|---|---|---|
| 512 | 2.5x | 2.1x | 1.7x | 1.4x | 1.1x | 0.9x | ~5900 |
| 2048 | 3.1x | 2.7x | 2.1x | 1.6x | 0.9x | 0.7x | ~3400 |
| 8192 | 6.5x | 4.6x | 2.9x | 1.8x | 0.7x | 0.5x | ~3100 |
| 32768 | 12.2x | 7.3x | 4.2x | 2.3x | 0.6x | 0.1x | ~3100 |

* Splat costs ~N x P (every Gaussian at every picked pixel): 0.4-1 ms per step at 256 Gaussians, 26 ms at 4096 x
  32768 and 186 ms at 8192 x 32768 (the intermediates outgrow the laptop GPU's cache / memory). The voxel / KNN step
  depends mostly on P (1.1 / 1.5 / 3.5 / 12.6 ms at 256 Gaussians) and little on N (each voxel sees K Gaussians).
* Break-even at ~3100-3400 Gaussians from 2048 points per step on, later (~5900) at 512: splat clearly wins at 3 %
  and 12 % (2-6x at the cluster's 8192 pixels per step), the 50 % setting (4096) sits just past the break-even.
* Not in the step time: the one-off set-up of each run (compile, CUDA-graph capture, the FAISS index), 5-80 s and
  recompiled for every new batch size -- it dominates short runs either way.
* Uncompiled (no Triton, e.g. the `ukbb` env) splat is slower than voxel at every size (Step cost, item 6): its dense
  (slices, pixels, Gaussians) intermediates need fusion.
* Fit quality at the defaults (10k steps, splat 8192 pixels, voxel ~18.8k voxels per step) is the same under each
  trainer's own forward model (25.6 / 32.0 / 40.2-40.5 dB at 256 / 1024 / 4096), but voxel-trained Gaussians lose
  1.0 / 3.0 / 15.3 dB under the evaluation's full sum over all Gaussians (`--eval-render splat`): far Gaussians are
  never constrained when each voxel only sees its K nearest.
* Expected on larger GPUs (not measured): splat's dense work scales with compute and bandwidth, the KNN step
  (gathers, scattered gradients, index rebuilds) much less -- the break-even should move to more Gaussians.

Reproduce: `python scripts/benchmarks/bench_splat_vs_knn.py --data-dir <sa_la_lowmotion400>` (36-48 fits of 1000
steps, restartable; rows -> `docs/splat_vs_knn_speed.csv`), then `python
scripts/benchmarks/bench_splat_vs_knn_figure.py [--gpu NAME]` (-> `docs/splat_vs_knn_speed.png`).
