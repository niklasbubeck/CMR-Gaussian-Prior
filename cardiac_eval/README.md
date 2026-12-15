# cardiac_eval: shared evaluation

The metrics, held-out-slice protocols, logged images and W&B logging of every method in this repository: the INR
baselines (`implicit_baselines/`) and the Gaussian prior (`gaussgen/`). Both import this package, so a number or an
image means the same thing whichever method produced it.

| module | contents |
|---|---|
| `sax.py` | `SaxSet`: the preprocessed SAX cines and long-axis views in [0, 1] (uint8 / 255), their sampling regions, per-subject affines, and the evaluation **planes** (acquired SAX slices, the planes halfway between them, LA views) each with its own geometry; NIfTI output |
| `subjects.py` | the split lists (`{train,val,test}_subjects.txt`), subject selection (`--split`, `--start-index`, `--n-subjects`), `subjects.json` records |
| `psf.py` | the slice profile of every method (SAX 8 mm, LA 6 mm, 1 px in-plane FWHM; `--psf on/off`, default on) and the INR baselines' Monte Carlo samples |
| `planes.py` | world positions of a plane's pixels, with PSF offsets along the plane's own axes, and the fixed per-plane seed |
| `metrics.py` | PSNR, SSIM, LPIPS, FID / KID and their bundles (`image_metrics`, `volume_metrics`, `volume_scores`) |
| `holdout.py` | held-out SAX slices (`Holdout`: `none`, `keep<N>`, `every<K>`, `stride<K>`) and the linear-interpolation reference (`linear`) |
| `evaluation.py` | the `Evaluator`: renders the subjects of a `SaxSet` through a callback and scores them (all of the metrics below); `add_eval_args` |
| `cohort.py` | statistics of a per-subject run over its subjects (`metrics.csv`, `cohort_summary.csv`, pooled FID / KID from saved features) |
| `images.py` | montages: ground truth next to predictions, every image labelled, metrics burnt in (`comparison`, `between`, `montage`) |
| `volume.py` | whole-subject outputs through the same callback: SAX / LA / halfway-plane montages (stills, videos) and NIfTI predictions |
| `curves.py` | learning-curve PNGs from the CSV logs |
| `files.py` | JSON configs, atomic checkpoints, checkpoint listings, append-only CSV logs |
| `wandb_log.py` | `WandbRun` (the W&B run both methods log through), the naming conventions, `add_wandb_args` |
| `cli.py` | argparse types |
| `hardware.py` | the hardware of a fit (GPU, host, CUDA / torch, SLURM job / node): `record()` into `config.json`, `add_segment()` into `hardware.json`, `on_reference()` (A40 or not) |

The INR baselines keep their model-specific code in `implicit_baselines/shared/` (coordinates, layers,
optimisers, the training loops, the sampler, the Monte Carlo renderer `render.py`); the moved modules stay importable
under their old names there (aliases), so `from implicit_baselines.shared import sax` is `cardiac_eval.sax`.

## Evaluating a model

Any method is scored the same way: load the subjects' ground truth with `SaxSet`, wrap the model in a callback that
renders one plane, and hand it to the `Evaluator` (and, for images, `volume.evaluate_subject`):

```python
from cardiac_eval.sax import SaxSet
from cardiac_eval.evaluation import Evaluator
from cardiac_eval.planes import plane_points

sax = SaxSet(data_dir, subject_ids, frames="ed", device="cuda", la_views=("2ch", "3ch", "4ch"))

def render(plane, frames):                     # -> (len(frames), plane["X"], plane["Y"]) in [0, 1]
    out = torch.zeros(len(frames), plane["X"], plane["Y"], device="cuda")
    ij = plane["mask"].nonzero()               # region pixels only; everything else stays black
    world = plane_points(plane, ij)[:, 0]      # (N, 3) world mm of the pixel centres (plane["A"]: voxel -> world)
    for i, f in enumerate(frames):             # cardiac phase t = f * plane["frame_step"]
        out[i, ij[:, 0], ij[:, 1]] = model_at(world, f * plane["frame_step"], plane)   # through the slice profile
    return out.clamp(0, 1)

summary, per_subject = Evaluator(sax, "every2", ["psnr", "ssim", "lpips", "fid", "kid"], "cuda")(render)
```

The plane dicts carry everything a renderer needs: the subject index `si`, `kind` (`sax`, `interp`, `la`), the region
`mask`, the affine `A` (voxel `(i, j, k)` -> world mm, `k` = the plane's slice index), unit pixel axes and normal
`axes`, `spacing`, and `frame_step`. A method with its own data pipeline (gaussgen) only needs its model's world frame
to agree with the files' affines (both come from the same UK Biobank NIfTIs) and its intensities in [0, 1].

## Conventions

**Intensity.** Every image is in **[0, 1]**: the implicit baselines' preprocessing (each image clipped at its 99.5th
percentile and stored as uint8, read as uint8 / 255). The data range of every metric is 1. A method whose model works
in another range (gaussgen's [-1, 1]) remaps its predictions and references to [0, 1] before calling this package.

**Region.** Each acquired image has a sampling region, fixed at preprocessing: on a SAX slice the pixels within the
crop radius (100 mm) of the left-ventricular long axis that are real image (the circle), and its counterpart on each
long-axis view. Predictions are rendered inside the region only and are black (0) outside it. **The ground truth is
blacked out outside the region in exactly the same way** (`metrics.blackout`) before anything is scored or shown.

**What is scored where.**

| metric | pixels | why |
|---|---|---|
| PSNR | **region pixels only** (squared error over the region, pooled over a subject's slices and frames) | a pixel-wise error can drop the background exactly |
| SSIM | the **whole square image**, black background included | sliding 11 x 11 Gaussian windows need the neighbourhood of every pixel |
| LPIPS | the **whole square image**, black background included | a convolutional network (AlexNet) sees whole images |
| FID / KID | the **whole square images**, black background included | features of a network (Inception or a medical extractor) of whole images |

So the background **does** count for SSIM, LPIPS, FID and KID: identically black in prediction and ground truth, it
raises SSIM (and lowers LPIPS) a little for every method alike, and it is part of every image the FID / KID networks
see. Only PSNR excludes it.

**Hardware and fit times** (since 2026-11-19). Fit times (`train_seconds`) are compared on the cluster's A40
(`hardware.REFERENCE_GPU`), so every fit records where it ran: `config.json` has `hardware` (the process that wrote
it), and `hardware.json` holds one segment per process that worked on a folder (`{"segments": [{gpu, host, torch,
cuda, job_id, node, partition, time, start_step}, ...]}`; a resumed fit may continue on another GPU). It is written per
subject by the per-subject loops (INR `shared/per_subject.py`, gaussgen `fit.py`) and per run by the INR cohort
trainers (metalearn, feat_grid_cohort). Fits finished before 2026-11-19 were backfilled from `sacct` (`backfilled: true`). Runs on another GPU are mapped to A40 times in the
figures (`scripts/analysis/plot_cohort_vs_single.py`, `TIME_REFERENCE`); which jobs that concerns: `implicit_baselines/slurm/README.md`, Timing.

## Metrics

* **PSNR**: `10 log10(1 / MSE)` over region pixels (`psnr`, or `squared_error` to pool sums over images first).
* **SSIM**: Wang et al. 2004, Gaussian window 11 x 11, sigma 1.5, the mean of the SSIM map over the valid window
  positions of the whole image (`ssim`, `ssim2d`); `ssim3d` is gaussgen's 7^3 box-window volume SSIM for dense volumes.
* **LPIPS**: the `lpips` package, AlexNet (as gaussgen), [0, 1] mapped to [-1, 1], replicated to RGB, whole images
  (`LPIPS`, `lpips2d`); `lpips_2_5d` is gaussgen's mean over the slices of a volume along all three axes.
* **FID / KID**: torch-fidelity's implementations (the library gaussgen's FID uses). `FeatureExtractor(name)` wraps any
  extractor registered with the installed torch-fidelity; features are extracted once per image and pooled by the caller
  (over subjects, checkpoints, ...), then `fid` (Frechet distance of the feature Gaussians) and `kid` (unbiased MMD^2,
  cubic polynomial kernel, mean / std over 100 subsets of min(1000, N) features).
  * default extractor `inception-v3-compat` (the standard FID Inception), metric names `fid_<set>`, `kid_<set>`;
  * the medical extractors of [torch-fidelity-med](https://github.com/niklasbubeck/torch-fidelity-med)
    (`MEDICAL_EXTRACTORS`): `radimagenet-resnet50` (RadImageNet, 2D), `medmnist-resnet18` / `-50` (2D, need a local
    MedMNIST `_224` checkpoint), `med3dnet-10` ... `-200` (MedicalNet, 3D: whole volumes), and the fork's other
    extractors (`dinov2-vit-*`, `clip-*`, `vgg16`). Other extractors get their own metric names, e.g.
    `fid_radimagenet_recon`, `fid_med3dnet50_volume`: values of different extractors are not comparable.
  * `fid_2_5d` is gaussgen's 2.5D FID over sets of NIfTI volumes (torch-fidelity-med's `vol_mode='2_5d'`).
  * FID is biased upwards for small sets: compare only FIDs computed on equally sized sets. KID is unbiased.

Feature sets of the evaluations (`<set>`): `recon` (the fitted SAX slices), `holdout` (held-out slices),
`holdout_linear` (their linear-interpolation reference), `interp` (planes halfway between adjacent slices, which have no
ground truth) -- all against the real SAX slices; `la` (the long-axis views, against the real long-axis views);
`volume` (3D extractors: the whole SAX stack, against the real stacks).

Install: `pip install -e .` installs the fork [torch-fidelity-med](https://github.com/niklasbubeck/torch-fidelity-med)
straight from GitHub (same import name `torch_fidelity`, replacing upstream torch-fidelity) together with `einops` and
`monai-generative`, which it imports. Weights are downloaded to the torch hub cache on first
use (Inception, AlexNet, RadImageNet via torch hub; MedicalNet via gdown from Google Drive): cache them on a login node
before running on compute nodes without internet.

## Held-out slices

`Holdout(spec)`: `none`; `keep<N>` keeps N slices spread evenly over the stack (`round(linspace(0, S - 1, N))`) and
holds out the rest (the legacy LMDB runs of gaussgen used keep8); `every<K>` holds out slices `k % K == K // 2` (the
implicit baselines' older `--holdout-every K`) -- the evaluation protocol is **every2**; `stride<K>` keeps 1 slice in
every K and holds out the other K - 1: slices `k % K == o` kept with `o = ((S - 1) % K) // 2`, so the `(S - 1) % K`
slices that do not fill a stride step are split over both ends of the stack, the larger half at the end (stride3 of 9
slices keeps 1, 4, 7; stride4 of 12 keeps 1, 5, 9; stride4 of 10 keeps 0, 4, 8; `stride2` = `every2`). Held-out slices are never fitted and are scored separately
(`*_holdout`), next to the **linear-interpolation reference** (`linear`, as gaussgen): each held-out slice as the linear
interpolation of its nearest kept neighbours (a copy of the nearest kept slice beyond the kept range), scored the same
way (`*_holdout_linear`).

## Images

Every logged montage shows images as the metrics see them -- [0, 1] gray, black outside the region, ground truth
included -- and never an unmasked image. Each image carries a label strip: `GT <slice>` for ground truth (`held` for a
held-out slice), the method's label and its PSNR over the region for a prediction. The header states the column
order, which columns are ground truth and which are predictions, and the pooled PSNR per method. Planes without
ground truth (halfway between two slices) are shown between the two acquired slices: `GT k | prediction | GT k + 1`.

The long-axis montage (`<stem>_la.png`, `volume.evaluate_subject`) shows each view as `GT | <method> LA PSF |
<method> no PSF | SA linear | <method> SA PSF` whenever the method's render callback honours slice-profile overrides
(`planes.slice_profile`; the INR baselines' and gaussgen's renderers do): the rendering through the view's own
long-axis profile (what the `*_la` metrics score), the same without a PSF (point samples), the acquired SAX stack's
kept slices linearly interpolated onto the view (`volume.stack_linear_on_plane`: bilinear in-plane, linear between
the two nearest kept slices, the nearest kept slice beyond them as in `holdout.linear`), and the rendering through
the SAX slices' profile (its
counterpart: what the SAX stack sees there). Each is compared with its own reference: the long-axis image for the
LA-profile rendering, the SA linear interpolation for the SA-profile one. Display only -- none of them is a metric.
