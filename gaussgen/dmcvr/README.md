# `dmcvr` — DMCVR baseline: the slice between two SAX slices

DMCVR (He et al., MICCAI 2023) is a conditional diffusion autoencoder. A slice is described by a global style code
(its encoder), the bottleneck features of a frozen segmentation network (MedFormer) and its DDIM noise code. The slice
between two given slices is generated from the interpolated codes: noise spherically, style and segmentation features
linearly.

The network code and the trained weights are the DMCVR reimplementation of the CaLID repository
(`github.com/niklasbubeck/calid`, `src/models/beatgans` and `src/models/segmentation/dim2`, commit `7fb61f4`,
Apache-2.0; see that repository's `THIRD_PARTY_NOTICES.md` for the origin of the BeatGANs / DiffAE and MedFormer code).
Unlike `gaussgen/calid`, nothing outside this repository is imported.

```
beatgans/      the diffusion autoencoder networks, copied unchanged
medformer/     the segmentation network, copied (one import changed: timm is not needed)
model.py       DMCVR (parameter names as in the checkpoint), load_dmcvr, lv_normalise
sampler.py     DDIM inversion and sampling on the spaced training schedule, slerp
interpolate.py interpolate (the slice between two slices), reconstruct, densify (repeated bisection)
scripts/verify.py   equality with the reference sampler; sanity PSNR on acquired slices
```

```python
from gaussgen.dmcvr import load_dmcvr, interpolate, densify
model = load_dmcvr()                                   # ckpt.3.pt of 2d_dmcvr_fixed, EMA weights
mid = interpolate(model, prev, nxt, alpha=0.5, steps=20)     # (B, H, W) in [-1, 1]
dense = densify(model, stack, k=1)                     # (2S - 1, H, W)
```

## Checkpoint

`/path/to/dmcvr/ckpt.pt` (epoch 1489, 263,907
steps; the latest of three). The network configuration is read from `model_config.yaml` of that run. The EMA weights
are loaded (as the repository's evaluation does); they contain the segmentation network, so no second checkpoint is
needed. 196.3 M parameters: 168.2 M diffusion autoencoder, 28.1 M segmentation network.

## Input convention

Trained on UK Biobank SAX slices of 128 x 128 pixels at the acquired pixel size, repeated to three channels, with
intensities scaled so that the LV blood pool is 0.5, clipped to [0, 1] and mapped to [-1, 1] (`lv_normalise`).
The slices of this repository's world-frame dataset are 111 x 111 pixels in [0, 1] (99.5th percentile); they have to
be padded or resized to 128 and can be rescaled with `lv_normalise(img, lv_mean)`. Which of these is used is a choice
of the evaluation, not of this package.

## Verification

`python -m gaussgen.dmcvr.scripts.verify` compares this package with the repository's `SpacedSampler` and
`SphericalLinearInterpolator` driven as in its `DMCVR.interpolate`: the noise code, the reconstruction and the
interpolated slice are identical (maximum difference 0). On 27 acquired slices of 4 validation subjects (20 DDIM
steps, whole image, inputs `[0, 1] * 2 - 1`):

| | padded to 128 | resized to 128 |
|---|---|---|
| reconstruction of a slice through its own codes | 29.2 dB | 30.4 dB |
| slice generated between its two neighbours | 19.8 dB | 19.9 dB |
| linear interpolation of the two neighbours | 19.2 dB | 18.4 dB |
