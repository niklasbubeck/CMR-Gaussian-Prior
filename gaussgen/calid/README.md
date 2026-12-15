# `calid` — CaLID baseline: sparse SAX stack → isotropic volume

Wrapper around the CaLID densification model (code: the MedCLDM checkout; weights from the CaLID authors), both
outside this repository under `$GAUSSGEN_CALID_ROOT` (see docs/data.md). Used as the baseline of the held-out-slice
evaluation (`scripts/eval/calid_heldout.py`). The early dense pipeline also fitted Gaussians to CaLID volumes;
the current method does not.

The paper's evaluation calls it through `python -m gaussgen.calid.scripts.densify_heldout` (see
`scripts/eval/calid_heldout.py`).

## Layout

```
model.py            load the CaLID model, sampler and interpolator from MedCLDM
densify.py          bisection geometry, tensor plumbing, the pipeline
scripts/densify_heldout.py  densify the given slices of an evaluation stack
```

Output per subject, matching what `gaussian_splatting/data/loading.py` opens:

```
<out>/<id>/superresolution.nii                (H, W, S') float32, [-1, 1]
<out>/<id>/superresolution_segmentation.nii   (H, W, S') int16, BG/LV/MYO/RV
<out>/<id>/densify.json                       k, steps, spacing, checkpoints
```

## Which checkpoint is the real one

Every config in `MedCLDM/configs/calid/` points `ckpt_path` at
`CaLID_saved/outputs/calid/2d_calid/train/models/ckpt.2.pt`, **which does not
exist** — the repository was renamed after training. The trained 2D CaLID weights (`2d_medcldm/.../ckpt.2.pt` in
the authors' outputs) are expected at

```
$GAUSSGEN_CALID_ROOT/checkpoints/calid_2d.pt          (+ checkpoints/medformer_seg.pt, MedCLDM/)
```

confirmed by structure: `unet` / `vae` / `clip` / `controlnet` submodules and
`controlnet.input_hint_block.0.weight` of shape `(16, 6, 3, 3)`, matching
`hint_channels: 6`. `model.py` overrides the stale path, so the shipped config
is still the source of truth for everything else.

`mode` stays at its default `"original"` — conditioning concatenates the raw
neighbour slices. The `_vae` config variants carry `ckpt_path: null` and were
never trained.

## The through-plane spacing differs from `data/superresolution/`

CaLID bisects: one iteration takes S slices to 2S − 1, inserting each generated
slice at the **midpoint** between its neighbours. After k iterations the spacing
is therefore exactly `spacing₀ / 2^k`, and every original slice keeps its
original position.

The evaluator that produced the released volumes instead scaled the
through-plane column by the slice-count ratio:

```python
scale = s_old / s_new                      # diffusion_evaluator.py
new_spacing[2, 2] = spacing_0 * scale
```

For 10 → 73 that is `10 × 10/73 = 1.370 mm` where bisection gives `10/8 =
1.250 mm`. It preserves total slab extent (73 × 1.370 = 100 mm) rather than the
span of slice centres, which is what bisection actually resamples.

Measured on one subject, the acquired apical slice sits at

```
input     idx  9  ->  [-71.58, 171.77, 148.55]
this code idx 72  ->  [-71.58, 171.77, 148.55]     exact
released  idx 72  ->  [-77.96, 176.77, 145.59]     8.6 mm away
```

and `max |out[8i] − in[i]| = 6e-08` here, i.e. every acquired slice is recovered
exactly at its bisection index.

Because the factor depends on S, the error is **subject-dependent**: the
released volumes carry 1.340–1.385 mm for S = 9..13 where all should be 1.250 mm.
That propagates into anything geometric fitted on top — primitive positions, the
cardiac frame's long axis, and any volume or wall-thickness measure. Primitives
in `data/frg_dataset/` were fitted to those volumes.

`--legacy-affine` reproduces the old behaviour if you need to regenerate the
previous dataset exactly.

## Notes

**Namespace collision.** MedCLDM's package is also called `src`. Aliasing it
does not work, because `src/models/models.py` does `from src.utils import *`.
`model.py` therefore swaps `sys.modules['src']` for the duration of import and
construction, then hands the name back. Everything the model needs must be
built inside that block.

**Isotropy target.** `--iterations 0` (default) picks the smallest k with
`spacing_z / 2^k ≤ in-plane`. For UK Biobank that is k = 3 (10 → 1.25 mm against
1.83 mm in-plane), which matches the released volumes' slice counts exactly.

**Intensity.** Input is `[0, 1]`, CaLID works in `[-1, 1]`, and the released
volumes were written in `[-1, 1]` — which is what `data/loading.py` expects, so
that is the default. `--range01` writes `[0, 1]` instead.

**Three channels.** The VAE and UNet are RGB-shaped (`in_channels: 3`). A
magnitude slice is replicated across channels on the way in and the three are
averaged on the way out, as in the CaLID evaluators.

**This does not create new subjects.** It densifies the ones already extracted.
`data/sparse_acquisition/` currently holds 16.

## Held-out-slice evaluation (current pipeline)

`scripts/eval/calid_heldout.py` scores CaLID with the shared evaluation in three stages (export of the given slices,
densification, scoring). The densification runs in the CaLID environment with the repository's own `Calid.upsample`:

```bash
# root with MedCLDM -> the calid checkout, checkpoints/calid_2d.pt, checkpoints/aekl_2d.pt
GAUSSGEN_CALID_ROOT=<root> ~/.conda/envs/calid/bin/python -m gaussgen.calid.scripts.densify_heldout --dir <out>
```

`load_calid(medaekl_path=..., ema=True)` takes the VAE checkpoint explicitly (the config's path is relative to the
training machine; the file is identical to the `vae.*` weights inside the CaLID checkpoint) and loads the EMA weights,
which the repository's evaluation uses. Results: `assets/results/generative_baselines/`.
