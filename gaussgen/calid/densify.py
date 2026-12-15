"""
Sparse SAX stack -> isotropic volume, via CaLID's recursive bisection.

`Calid.upsample` inserts one generated slice between every pair of adjacent
slices and repeats, so one iteration takes S slices to 2S - 1 and k iterations
take S to (S - 1) * 2^k + 1. Physically, every generated slice lands on the
midpoint between its neighbours: after k iterations the slice spacing is exactly

    spacing_k = spacing_0 / 2^k

and the original slices keep their original positions, the first one included.

Why the affine here differs from the released volumes
-----------------------------------------------------
The evaluator that produced `data/superresolution/` scales the through-plane
column by the *slice-count* ratio:

    scale = s_old / s_new                       # diffusion_evaluator.py
    new_spacing[2, 2] = spacing_0 * scale

For 10 -> 73 that gives 10 * 10/73 = 1.370 mm where bisection gives 10/8 =
1.250 mm, a 9.6% stretch along the long axis. It preserves total slab extent
(73 * 1.370 = 100 mm = 10 * 10 mm) rather than the span of slice *centres*,
which is what bisection actually resamples: the generated slices interpolate
between centres, so the first and last centre must stay put and the span stays
9 * 10 = 90 mm = 72 * 1.25 mm.

The error is not constant across the cohort, because it depends on S: the
released volumes carry 1.340-1.385 mm for S = 9..13 where all should be 1.25 mm.
So it introduces a *subject-dependent* long-axis scaling, which propagates into
anything geometric fitted on top -- primitive positions, the cardiac frame's
long axis, and any volume or wall-thickness measure.

This module uses the bisection spacing. `--legacy-affine` reproduces the old
behaviour if you need to regenerate the previous dataset exactly.

Intensity convention
--------------------
Input `sa_ED_cropped.nii.gz` is in [0, 1]. CaLID operates in [-1, 1]. The
released volumes were written back in [-1, 1], which is what
`gaussian_splatting/data/loading.py` expects, so that is the default here;
`--range01` writes [0, 1] instead.
"""

from __future__ import annotations

import numpy as np
import torch

from .batched import batched_upsample

# Label convention of the MedFormer segmenter, matching
# gaussian_splatting/data/labels.py: BG, LV, MYO, RV.
N_SEG_CLASSES = 4


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #

def iterations_for_isotropy(spacing_mm: np.ndarray) -> int:
    """Smallest k with through-plane spacing / 2^k <= the in-plane spacing.

    UK Biobank SAX is 1.83 mm in-plane against 10 mm through-plane, so k = 3
    (10 -> 1.25 mm). That matches the released volumes, which are all k = 3.
    """
    in_plane = float(min(spacing_mm[0], spacing_mm[1]))
    through = float(spacing_mm[2])
    k = 0
    while through / (2 ** k) > in_plane:
        k += 1
    return k


def slices_after(n_slices: int, k: int) -> int:
    return (n_slices - 1) * (2 ** k) + 1


def bisected_affine(affine: np.ndarray, k: int) -> np.ndarray:
    """Affine after k bisections: the through-plane column shrinks by 2^k.

    The origin is untouched -- slice 0 of the output is slice 0 of the input.
    Output index j maps to input index j / 2^k, so j = 2^k * i recovers input
    slice i exactly, for every i.
    """
    out = affine.copy().astype(np.float64)
    out[:3, 2] = affine[:3, 2] / (2 ** k)
    return out


def legacy_affine(affine: np.ndarray, n_old: int, n_new: int) -> np.ndarray:
    """The released convention: through-plane column scaled by n_old / n_new."""
    out = affine.copy().astype(np.float64)
    out[:3, 2] = affine[:3, 2] * (n_old / n_new)
    return out


# --------------------------------------------------------------------------- #
# Tensor plumbing
# --------------------------------------------------------------------------- #

def to_model_input(volume: np.ndarray, device: str) -> torch.Tensor:
    """(H, W, S) in [0, 1] -> (1, 3, S, H, W) in [-1, 1].

    Three channels because the VAE and UNet are RGB-shaped (`in_channels: 3`);
    a magnitude slice is replicated, exactly as the CaLID evaluators do.
    """
    v = np.clip(np.asarray(volume, dtype=np.float32), 0.0, 1.0)
    t = torch.from_numpy(np.ascontiguousarray(v.transpose(2, 0, 1)))   # (S,H,W)
    t = t[None, None].repeat(1, 3, 1, 1, 1).to(device)                 # (1,3,S,H,W)
    return t * 2.0 - 1.0


def from_model_output(x: torch.Tensor, range01: bool = False) -> np.ndarray:
    """(1, 3, S, H, W) in [-1, 1] -> (H, W, S).

    The three channels are averaged rather than indexed: they are replicas of
    one another at the input, but the decoder does not constrain them to stay
    identical, and averaging is what produced the released volumes.
    """
    v = x[0].mean(dim=0)                                   # (S, H, W)
    v = v.permute(1, 2, 0).float().cpu().numpy()           # (H, W, S)
    return (v + 1.0) / 2.0 if range01 else v


# --------------------------------------------------------------------------- #
# The pipeline
# --------------------------------------------------------------------------- #

@torch.no_grad()
def densify(volume: np.ndarray, affine: np.ndarray, model, sampler, interpolator,
            k: int, steps: int = 8, device: str = 'cuda',
            range01: bool = False, use_legacy_affine: bool = False,
            alpha: float = 0.5):
    """Densify one SAX stack.

    Args:
        volume: (H, W, S) intensities in [0, 1].
        affine: (4, 4) voxel -> world of the input stack.
        k:      bisection iterations; spacing shrinks by 2^k.
        steps:  DDIM steps per sampling pass. The CaLID upsampler config uses 8,
                which is the setting behind the paper's efficiency claim.

    Returns:
        dense:  (H, W, S') volume.
        affine: (4, 4) for the densified grid.
    """
    x = to_model_input(volume, device)
    dense = model.upsample(x, sampler, interpolator, device,
                           scale=k, steps=steps, clip_denoised=False, alpha=alpha)
    out = from_model_output(dense, range01=range01)

    n_old, n_new = volume.shape[2], out.shape[2]
    expected = slices_after(n_old, k)
    if n_new != expected:
        raise RuntimeError(f'expected {expected} slices after {k} bisections of '
                           f'{n_old}, got {n_new}')
    aff = (legacy_affine(affine, n_old, n_new) if use_legacy_affine
           else bisected_affine(affine, k))
    return out, aff


@torch.no_grad()
def segment(dense: np.ndarray, segmenter, device: str = 'cuda',
            range01: bool = False, chunk: int = 8) -> np.ndarray:
    """Per-slice 4-label segmentation of a densified volume.

    The segmenter was trained on the same [-1, 1] three-channel slices the
    diffusion model consumes, so a volume written in [0, 1] is mapped back
    before it is scored.
    """
    v = np.asarray(dense, dtype=np.float32)
    if range01:
        v = v * 2.0 - 1.0
    t = torch.from_numpy(np.ascontiguousarray(v.transpose(2, 0, 1)))   # (S,H,W)
    t = t[:, None].repeat(1, 3, 1, 1).to(device)                       # (S,3,H,W)

    labels = []
    for s in range(0, t.shape[0], chunk):
        logits = segmenter(t[s:s + chunk])
        labels.append(torch.softmax(logits, dim=1).argmax(dim=1).cpu())
    lab = torch.cat(labels).numpy().astype(np.int16)                   # (S,H,W)
    return np.ascontiguousarray(lab.transpose(1, 2, 0))                # (H,W,S)


# --------------------------------------------------------------------------- #
# Spatio-temporal densification
# --------------------------------------------------------------------------- #

def alphas_for(k: int) -> list[float]:
    """Fractional gap positions that never coincide with an acquired slice.

    Recursive bisection reproduces the originals at every `j = 0 (mod 2^k)`.
    Taking odd multiples of `1/2^(k+1)` instead gives the same `s0/2^k` spacing
    with no position landing on an input slice:

        k = 2  ->  1/8, 3/8, 5/8, 7/8      spacing s0/4, all synthetic
    """
    return [j / 2 ** (k + 1) for j in range(1, 2 ** (k + 1), 2)]


def resample_time(vol: np.ndarray, n_out: int) -> np.ndarray:
    """(..., T) -> (..., n_out), linear on a periodic axis.

    The cardiac cycle is closed, so the last acquired frame neighbours the
    first; the interpolation wraps rather than clamping. Decimating instead
    (every 2nd of 50) would be exact but cannot hit 32, which is the only frame
    count the 3D model accepts.
    """
    t_in = vol.shape[-1]
    pos = np.linspace(0.0, t_in, n_out, endpoint=False)
    lo = np.floor(pos).astype(int) % t_in
    hi = (lo + 1) % t_in
    w = (pos - np.floor(pos)).astype(np.float32)
    return vol[..., lo] * (1.0 - w) + vol[..., hi] * w


def temporal_affine(affine: np.ndarray, k: int) -> np.ndarray:
    """Through-plane column shrinks by 2^k; origin moves to the first alpha.

    Unlike `bisected_affine`, slice 0 of the output is *not* slice 0 of the
    input -- the first generated slice sits `1/2^(k+1)` of a gap in, so the
    origin shifts by that fraction of the original through-plane column.
    """
    out = affine.copy().astype(np.float64)
    col = affine[:3, 2].astype(np.float64)
    out[:3, 3] = affine[:3, 3].astype(np.float64) + col * alphas_for(k)[0]
    out[:3, 2] = col / (2 ** k)
    return out


@torch.no_grad()
def densify_temporal(volume: np.ndarray, affine: np.ndarray, model, sampler,
                     interpolator, k: int, n_frames: int = 32, steps: int = 8,
                     device: str = 'cuda', range01: bool = False,
                     max_batch: int | None = None):
    """Densify a 4D SAX cine, emitting no acquired slice.

    Args:
        volume: (H, W, S, T) intensities in [0, 1].
        affine: (4, 4) voxel -> world of the input stack.
        k:      target spacing is s0 / 2^k.

    Returns:
        dense:  (H, W, (S-1) * 2^k, n_frames)
        affine: (4, 4) for the densified grid.

    Built by bisecting to level k+1 and keeping the odd slices.

    Fractional alphas do NOT work here, though the signature invites it.
    `Calid.upsample` builds `cond_current = dict(prev=img1, next=img2)` and
    feeds it to the sampler unchanged for every alpha; only the latent
    initialisation `xt` moves. The ControlNet hint therefore always asks for
    "the slice between img1 and img2", and the conditioning dominates the
    sampling: measured, four alphas from 1/8 to 7/8 produced images differing
    by MAE 0.005-0.012 where adjacent gaps differ by 0.063-0.101. They are the
    same midpoint plus sampling noise. (`DiffAE.upsample_original` interpolates
    its *style* conditioning with alpha, which is why alpha is meaningful there
    and inert here.)

    Bisection only ever needs midpoints, so it is unaffected. At level k+1 the
    originals sit at `j = 0 (mod 2^(k+1))`, so every odd `j` is a genuine
    recursive midpoint and none coincides with an acquired slice; keeping the
    odd ones gives spacing `s0/2^k` as required. Cost is 2.33x a plain level-k
    bisection.
    """
    vol = resample_time(volume, n_frames)                 # (H, W, S, T')
    x = torch.from_numpy(np.ascontiguousarray(
        vol.transpose(2, 3, 0, 1))).float().to(device)    # (S, T, H, W)
    x = (x * 2.0 - 1.0)[None, None].repeat(1, 3, 1, 1, 1, 1)

    y = batched_upsample(model, sampler, interpolator, x, device, scale=k + 1,
                         steps=steps, alpha=0.5, max_batch=max_batch)
    stack = y[0, 0, 1::2].detach().cpu()                   # odd -> all synthetic
    del y
    torch.cuda.empty_cache()

    dense = stack.numpy().transpose(2, 3, 0, 1)            # (H, W, S', T)
    if range01:
        dense = (dense + 1.0) / 2.0
    expected = (volume.shape[2] - 1) * 2 ** k
    if dense.shape[2] != expected:
        raise RuntimeError(f'expected {expected} slices, got {dense.shape[2]}')
    return dense.astype(np.float32), temporal_affine(affine, k)


@torch.no_grad()
def densify_frames_2d(volume: np.ndarray, affine: np.ndarray, model, sampler,
                      interpolator, k: int, n_frames: int | None = None,
                      frame_step: int | None = 2, steps: int = 8,
                      device: str = 'cuda', range01: bool = False,
                      progress=None, max_batch: int | None = None):
    """The 2D baseline: densify each frame independently.

    Identical construction to `densify_temporal` -- same k+1 bisection, same
    odd-slice selection, same temporal resampling -- so the only difference is
    the model. That makes the two directly comparable, which is the point: it
    isolates what the spatio-temporal model buys over per-frame densification.

    Args:
        volume: (H, W, S, T) in [0, 1].

    Returns:
        dense:  (H, W, (S-1) * 2^k, T')
        affine: (4, 4)

    T' is `ceil(T / frame_step)` when decimating (the default), or `n_frames`
    when a count is forced.
    """
    # Decimation by default, resampling only if a frame count is forced.
    # The 2D model has no frame-count constraint -- that was the 3D model's
    # VAE/UNet divisibility -- so every 2nd of the acquired 50 frames can be
    # used *as acquired*, with no temporal interpolation anywhere in the
    # pipeline. That is strictly better supervision than resampling to 32.
    if n_frames is not None:
        vol = resample_time(volume, n_frames)
    else:
        vol = volume[..., ::frame_step]
    n_frames = vol.shape[-1]
    out_frames = []
    for n in range(n_frames):
        x = torch.from_numpy(np.ascontiguousarray(
            vol[:, :, :, n].transpose(2, 0, 1))).float().to(device)
        x = (x * 2.0 - 1.0)[None, None].repeat(1, 3, 1, 1, 1)   # (1,3,S,H,W)
        y = batched_upsample(model, sampler, interpolator, x, device,
                             scale=k + 1, steps=steps, alpha=0.5,
                             max_batch=max_batch)
        out_frames.append(y[0, 0, 1::2].detach().cpu())         # (S', H, W)
        del x, y
        torch.cuda.empty_cache()
        if progress is not None:
            progress(n + 1, n_frames)

    stack = torch.stack(out_frames, -1)              # (S', H, W, T)
    dense = stack.numpy().transpose(1, 2, 0, 3)      # (H, W, S', T)
    if range01:
        dense = (dense + 1.0) / 2.0
    return dense.astype(np.float32), temporal_affine(affine, k)


def temporal_lowrank(dense: np.ndarray, rank: int) -> np.ndarray:
    """Project a (H, W, S, T) volume onto its top-`rank` temporal components.

    Per-frame densification produces frames that are independent draws, so the
    sequence carries incoherent frame-to-frame variation that real cine does
    not. Cardiac motion is strongly low-rank in time -- an acquired UK Biobank
    cine holds ~96% of its temporal energy in 8 components -- whereas that
    variation is high-rank. Truncating the temporal SVD therefore removes the
    flicker and leaves the motion.

    The temporal mean is held out of the decomposition so `rank` counts
    components of *motion*, not of anatomy.

    Measured on one subject at rank 8: flicker 0.0096 -> 0.0061 (the acquired
    cine itself is 0.0074) while motion amplitude falls only 0.0162 -> 0.0153.
    """
    if rank <= 0 or rank >= dense.shape[-1]:
        return dense
    X = dense.reshape(-1, dense.shape[-1])
    mean = X.mean(1, keepdims=True)
    U, S, Vt = np.linalg.svd(X - mean, full_matrices=False)
    out = (U[:, :rank] * S[:rank]) @ Vt[:rank] + mean
    return out.reshape(dense.shape).astype(dense.dtype)


# --------------------------------------------------------------------------- #
# Through-plane artefact suppression
# --------------------------------------------------------------------------- #

def zaxis_lowrank(vol: np.ndarray, rank: int = 16, joint_time: bool = True):
    """Truncate the volume's rank along z, to suppress bisection artefacts.

    CaLID synthesises each midpoint slice from its two neighbours, and does so
    independently per gap. Nothing couples one gap to the next, so a structure
    that should sweep smoothly through the stack instead zigzags: in a long-axis
    reformat the wall boundaries visibly step from slice to slice.

    Stacking the slices as rows of a matrix and truncating its SVD removes the
    components that carry that step pattern. It works because real anatomy
    varies smoothly along z and is therefore concentrated in the leading
    singular vectors, while slice-to-slice inconsistency is spread across the
    tail. Measured on one subject (32 slices, rank 16 keeps 99.3% of the energy):

        rank    z-roughness   in-plane sharpness   PSNR vs input
        orig        0.06696              0.01858               -
        16          0.04409              0.01737           36.61
        12          0.03603              0.01650           33.81
         8          0.02513              0.01464           30.02

    Rank 16 removes 34% of the through-plane roughness for 6.5% of the in-plane
    sharpness. A z-blur matched on that sharpness cost removes only 26%, so the
    truncation is genuinely selective rather than smoothing in disguise -- but
    it is still a global linear filter, and it cannot tell a real apical
    transition from an interpolation step. Rank 8 visibly softens the wall.

    Args:
        vol:        (H, W, S) or (H, W, S, T).
        rank:       singular values kept; <= S.
        joint_time: one basis for the whole cine rather than one per frame.
                    The anatomy is the same at every phase, so sharing the
                    basis constrains the fit and keeps frames consistent.
    """
    v = np.asarray(vol, np.float32)
    four_d = v.ndim == 4
    if not four_d:
        v = v[..., None]
    H, W, S, T = v.shape
    rank = int(min(rank, S))
    out = np.empty_like(v)

    def fit(M):
        mu = M.mean(1, keepdims=True)
        U, sv, Vt = np.linalg.svd(M - mu, full_matrices=False)
        return (U[:, :rank] * sv[:rank]) @ Vt[:rank] + mu

    if joint_time:
        M = v.transpose(2, 0, 1, 3).reshape(S, -1)
        out = fit(M).reshape(S, H, W, T).transpose(1, 2, 0, 3)
    else:
        for t in range(T):
            M = v[:, :, :, t].transpose(2, 0, 1).reshape(S, -1)
            out[:, :, :, t] = fit(M).reshape(S, H, W).transpose(1, 2, 0)
    return out.astype(np.float32) if four_d else out[..., 0].astype(np.float32)


def z_roughness(vol: np.ndarray) -> float:
    """Mean |second difference| along z -- the zigzag the truncation targets."""
    return float(np.abs(np.diff(np.asarray(vol, np.float32), n=2, axis=2)).mean())
