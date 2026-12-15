"""
Differentiable rendering of primitives at MR slice planes -- R_Seen for cardiac.

This is what makes the photometric block available at all. The paper's
`R_Seen` needs a 3DGS rasteriser; `gsplat` is not installed here, and it would
be the wrong tool regardless. A rasteriser does perspective alpha compositing
along rays. An MR slice is a *parallel-projection sample of a plane* integrating
over a ~10 mm slab -- there is no ray and no occlusion.

The right forward model is the one already used to fit the primitives:
`evaluate_knn`, a normalised mixture. It is differentiable and passes gradients
to mu, log_s, quat, logit_w and feat, so `grad_z R_Seen` comes out with no new
dependency.

Slab integration, in closed form
--------------------------------
A voxel does not sample the plane, it averages over the slice thickness. Rather
than sampling several depths and averaging -- which costs one full evaluation
per depth -- the slab is folded into the covariance:

    Sigma_obs = Sigma + (thickness^2 / 12) * n n^T

Gaussians are closed under convolution, so convolving the mixture with the slab
profile along the slice normal `n` is exactly an additive term in the
covariance. The `thickness^2 / 12` is the variance of a uniform slab of that
width; a Gaussian slice profile would use its own sigma^2 instead. One
evaluation, no sampling, and the partial-volume averaging the acquisition
actually performs is represented rather than approximated at the slice centre.

Following Dannecker et al. (MIDL 2026), who use the same closure for
slice-to-volume reconstruction of fetal brain MRI.
"""

from __future__ import annotations

import math
import os

import torch
from torch import Tensor

from ...gaussian_splatting.model.gaussians3d import quat_to_rotmat
from ...gaussian_splatting.model.render import evaluate_knn, knn_indices

SLICES = {'mu': slice(0, 3), 'log_s': slice(3, 6), 'quat': slice(6, 10),
          'logit_w': slice(10, 11), 'feat': slice(11, 12)}


# PSF forward model (as gaussian_splatting/model/psf.py and evaluation.volume.psf_cov): a Gaussian
# slice profile with FWHM = slice thickness along the normal and FWHM = one pixel in-plane, added to every
# covariance with the amplitude factor sqrt(det S / det(S + S_psf)). Off by default (targets sampled at the
# slice centre); `train_cardiac --render-psf` switches it on for the rendering loss, the gradient channels
# and photometric guidance alike, so the photometric terms see the forward model the targets were fit with
# (targets fitted with `FitConfig.psf`).
PSF = {'on': False, 'thickness': 8.0 / 60.0}
_FWHM = 2.0 * math.sqrt(2.0 * math.log(2.0))


def set_psf(on: bool, thickness_mm: float = 8.0, length_scale_mm: float = 60.0) -> None:
    PSF['on'], PSF['thickness'] = bool(on), thickness_mm / length_scale_mm


# Parameter layout of the primitives. 'mcmc' = the 12 channels above (StaticFitter). 'chol' = the world-space
# Cholesky fits (gaussian_splatting_chol, data_world.WorldGaussianDataset): 10 unconstrained channels
#   0:3 mu (world mm / length_scale) | 3:6 L_diag raw | 6:9 L_offdiag raw | 9:10 raw intensity
# with the fitter's own maps: precision P = L L^T, diag(L) = 1/max_scale + (1/min_scale - 1/max_scale)
# sigmoid(L_diag), off-diagonal (rows 1,2,2 / cols 0,0,1) = tanh(L_offdiag) / min_scale, intensity =
# softplus(raw) in [0, 1]. No per-Gaussian weight. The render mode is the fits' own (the dataset's
# builder.render): a normalised mixture (partition of unity, 'mean') or, additive, the plain sum of
# weight x intensity (chol only).
LAYOUT = {'kind': 'mcmc', 'length_scale': 60.0, 'min_scale': 0.5, 'max_scale': 40.0, 'additive': False}
CHOL_CHANNELS = 10


def set_layout(kind: str, length_scale_mm: float = 60.0, min_scale_mm: float = 0.5,
               max_scale_mm: float = 40.0, additive: bool = False) -> None:
    if kind not in ('mcmc', 'chol'):
        raise ValueError(f'unknown layout {kind!r}')
    if additive and kind != 'chol':
        raise ValueError('the additive render mode needs the chol layout')
    LAYOUT.update(kind=kind, length_scale=float(length_scale_mm), min_scale=float(min_scale_mm),
                  max_scale=float(max_scale_mm), additive=bool(additive))


def chol_L(params: Tensor) -> Tensor:
    """(K, >=9) chol-layout params -> (K, 3, 3) lower-triangular L of the precision, in mm^-1."""
    hi, lo = 1.0 / LAYOUT['min_scale'], 1.0 / LAYOUT['max_scale']
    d = lo + (hi - lo) * torch.sigmoid(params[:, 3:6])
    L = torch.diag_embed(d)
    off = torch.tanh(params[:, 6:9]) * hi
    r, c = torch.tril_indices(3, 3, -1, device=params.device)
    return L.index_put((torch.arange(len(L), device=L.device)[:, None], r[None], c[None]), off)


def chol_state(params: Tensor) -> dict[str, Tensor]:
    """chol-layout params (physical units) -> the evaluate_knn state in the canonical frame (mm / length
    scale), intensity mapped to the [-1, 1] the renderer compares against (linear, so the normalised mixture
    is unchanged; the additive sum maps back with feat + 1, see _combine)."""
    L = chol_L(params.float())
    eye = torch.eye(3, device=L.device, dtype=L.dtype).expand_as(L)
    Linv = torch.linalg.solve_triangular(L, eye, upper=False)            # Sigma = P^-1 = L^-T L^-1
    Sigma = (Linv.transpose(-1, -2) @ Linv) / LAYOUT['length_scale'] ** 2
    feat = 2.0 * torch.nn.functional.softplus(params[:, 9:10].float()) - 1.0
    return {'x': params[:, 0:3], 'Sigma': Sigma.to(params.dtype),
            'w': torch.ones(len(params), device=params.device, dtype=params.dtype),
            'feat': feat.to(params.dtype)}


def grid_psf_cov(grid: Tensor) -> Tensor:
    """(3, 3) slice-profile covariance from a (V, H, W, 3) pixel grid (canonical units): the in-plane pixel
    vectors give the pixel size and orientation, their cross product the normal. Taken from the slice with
    the largest pixel step, so zero-padded slices never define it."""
    u = grid[:, 1, 0] - grid[:, 0, 0]; v = grid[:, 0, 1] - grid[:, 0, 0]
    i = int(torch.argmax(u.norm(dim=-1) * v.norm(dim=-1)))
    u, v = u[i].float(), v[i].float()
    n = torch.linalg.cross(u, v); n = n / n.norm().clamp_min(1e-12)
    th = PSF['thickness']
    return (u[:, None] * u[None] + v[:, None] * v[None] + th * th * n[:, None] * n[None]) / _FWHM ** 2


def params_to_state(params: Tensor, thickness: float | Tensor | None = None,
                    normal: Tensor | None = None, psf_cov: Tensor | None = None) -> dict[str, Tensor]:
    """(K, C) -> the tensors `evaluate_knn` consumes, optionally slab-blurred.

    Args:
        params:    (K, C) in *physical* (denormalised) units, in the active LAYOUT
            (12 'mcmc' channels or 10 'chol' channels; extra semantic channels are ignored).
        thickness: slice thickness in the same units as the canonical frame
            (i.e. mm / length_scale_mm). None disables slab integration.
        normal:    (3,) slice normal in the cardiac frame.
    """
    if LAYOUT['kind'] == 'chol':
        st = chol_state(params)
        Sigma, w0, x, feat = st['Sigma'], st['w'], st['x'], st['feat']
    else:
        q = params[:, SLICES['quat']]
        q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        R = quat_to_rotmat(q)
        s = torch.exp(params[:, SLICES['log_s']]).clamp(1e-4, 1.0)
        Sigma = R @ torch.diag_embed(s ** 2) @ R.transpose(-1, -2)
        w0 = torch.sigmoid(params[:, SLICES['logit_w']]).squeeze(-1)
        x, feat = params[:, SLICES['mu']], params[:, SLICES['feat']]

    if thickness is not None and normal is not None:
        n = normal.to(params.device, params.dtype)
        n = n / n.norm().clamp_min(1e-8)
        var = (thickness ** 2) / 12.0            # uniform slab of that width
        Sigma = Sigma + var * (n[:, None] * n[None, :])[None]

    w = w0
    if psf_cov is not None:
        Sigma2 = Sigma + psf_cov.to(Sigma.dtype)[None]
        w = w * torch.sqrt(torch.linalg.det(Sigma.float()) / torch.linalg.det(Sigma2.float())).clamp_min(1e-12).to(w.dtype)
        Sigma = Sigma2
    return {'x': x, 'Sigma': Sigma, 'w': w, 'feat': feat}


def render_slices(params: Tensor, coords: Tensor, thickness=None, normal=None,
                  k_neigh: int = 32) -> Tensor:
    """Intensity at slice sample points.

    Args:
        params: (K, 12) physical units, requiring grad if a gradient is wanted.
        coords: (Q, 3) query points in the cardiac frame -- the pixel centres of
            the observed slices.

    Returns:
        (Q,) predicted intensity.
    """
    if LAYOUT['additive'] or RENDER['method'] == 'splat':
        raise NotImplementedError('the additive render mode and the splat method need full slice grids (render_grid)')
    st = params_to_state(params, thickness, normal)
    return evaluate_knn(coords, st['x'], st['Sigma'], st['w'], st['feat'],
                        k_neigh=k_neigh)[:, 0]


# ------------------------------------------------- fast path on pixel grids --
# The observed pixels lie on regular (V, H, W) grids, so the expensive part of
# `evaluate_knn` -- a nearest-neighbour search per pixel -- can be shared: one
# search of `cand` candidates per block x block pixel block, then each pixel's
# own k nearest among them. Distances come from each Gaussian's 10 quadratic
# coefficients (gather + dot) instead of per-pair triangular solves. Exact
# whenever a pixel's true k nearest are among its block's candidates, which on
# real batches held for every pixel (gradient cosine 1.000 vs the reference,
# a benchmark during development): 14x faster than evaluate_knn with compile.
# Truncating far Gaussians instead (tile / 3-sigma culling, as in splatting) is
# NOT equivalent: the mixture is normalised, so far Gaussians still decide the
# output where every weight is small.

def _combine(g, f, additive: bool):
    """The k weighted neighbours (last axis) -> the [-1, 1] value: the normalised mixture of f, or, additive,
    the plain sum of g x intensity, intensity = (f + 1) / 2 in [0, 1], mapped back to [-1, 1]."""
    if additive:
        return (g * (f + 1.0)).sum(-1) - 1.0
    return (g * f).sum(-1) / (g.sum(-1) + 1e-8)


def _quad_coeffs(x, Sigma):
    A = torch.cholesky_inverse(torch.linalg.cholesky(Sigma))
    b = (A @ x[..., None])[..., 0]
    c = (x * b).sum(-1)
    return torch.stack([A[:, 0, 0], A[:, 1, 1], A[:, 2, 2], 2 * A[:, 0, 1], 2 * A[:, 0, 2],
                        2 * A[:, 1, 2], -2 * b[:, 0], -2 * b[:, 1], -2 * b[:, 2], c], 1)


def _monomials(q):
    x, y, z = q.unbind(-1)
    return torch.stack([x * x, y * y, z * z, x * y, x * z, y * z, x, y, z, torch.ones_like(x)], -1)


def block_neighbours(grid: Tensor, x: Tensor, block: int = 4, cand: int = 64,
                     k: int = 32) -> Tensor:
    """grid (V, H, W, 3) pixel positions, x (K, 3) centres -> (V*H*W, k) indices."""
    V, H, W, _ = grid.shape
    if H % block or W % block:
        raise ValueError(f'grid {H}x{W} not divisible by block {block}')
    nb_h, nb_w = H // block, W // block
    cen = grid.reshape(V, nb_h, block, nb_w, block, 3).mean((2, 4)).reshape(-1, 3)
    cidx = knn_indices(cen, x, min(cand, x.shape[0]), search_dtype=torch.bfloat16)
    dev = grid.device
    bid = (torch.arange(V, device=dev)[:, None, None] * nb_h * nb_w
           + (torch.arange(H, device=dev)[None, :, None] // block) * nb_w
           + torch.arange(W, device=dev)[None, None, :] // block).reshape(-1)
    cand_px = cidx[bid]
    q = grid.reshape(-1, 3)
    d = (x[cand_px] - q[:, None]).square().sum(-1)
    return cand_px.gather(1, d.topk(min(k, cand_px.shape[1]), dim=1, largest=False).indices)


def _mixture_at(q, x, Sigma, w, feat, idx, additive: bool = False):
    """Normalised mixture at q over the given neighbours (quadratic-form distances)."""
    c0 = q.mean(0).detach()                      # centre: the expansion cancels large terms
    Wq = _quad_coeffs(x - c0, Sigma)
    maha = (_monomials(q - c0)[:, None, :] * Wq[idx]).sum(-1)
    g = w[idx] * torch.exp(-0.5 * maha.clamp_min(0))
    return _combine(g, feat[idx], additive)


try:                                             # compiled once per process; eager fallback
    _mixture_at_fast = torch.compile(_mixture_at, dynamic=True)
except Exception:                                # pragma: no cover
    _mixture_at_fast = _mixture_at


def render_grid(params: Tensor, grid: Tensor, thickness=None, normal=None,
                block: int = 4, cand: int = 64, k_neigh: int = 32,
                compiled: bool = True) -> Tensor:
    """`render_slices` for pixels on (V, H, W) grids, via shared block neighbours."""
    psf = None
    if PSF['on']:
        assert thickness is None, 'PSF and slab are alternative forward models'
        psf = grid_psf_cov(grid)
    st = params_to_state(params, thickness, normal, psf_cov=psf)
    if RENDER['method'] == 'splat':
        return _render_splat(grid, st['x'], st['Sigma'], st['w'], st['feat'][:, 0], compiled)
    idx = block_neighbours(grid, st['x'].detach(), block, cand, k_neigh)
    f = _mixture_at_fast if compiled else _mixture_at
    return f(grid.reshape(-1, 3), st['x'], st['Sigma'], st['w'], st['feat'][:, 0], idx, LAYOUT['additive'])


# ---------------------------------------------------------------- splat --
# RENDER['method'] 'splat': every Gaussian splatted onto each slice plane and summed at its pixels, no
# truncation -- the forward model of the slice-splatting fits (gaussian_splatting_chol/implemented/
# train_splat.py, a dataset's builder.trainer 'splat': the gauss_additive_* / gauss_pou_* training sets) with
# its footprint maths (plane_splat.py, shared with the evaluation renderer render.py). 'knn' (default): each
# pixel from its k nearest Gaussians (the fast path above), the forward model of the original trainer's fits.
# A truncated sum under-reports additive fits, whose every pixel is the plain sum over all Gaussians.
# Partition of unity as the fits: sum_g w_g c_g / (sum_g w_g + 1e-6) with the intensities c in [0, 1], mapped
# to the [-1, 1] the losses compare against. The (pixel x Gaussian) terms are recomputed in the backward pass
# (checkpointed chunks of planes, or of one plane's pixels), so a chunk holds about SPLAT_BUDGET of them.
RENDER = {'method': 'knn'}
SPLAT_BUDGET = 2 ** 25


def set_render_method(method: str) -> None:
    if method not in ('knn', 'splat'):
        raise ValueError(f'unknown render method {method!r}')
    RENDER['method'] = method


def _splat_chunk(w, w0, peak, a, b, d, c, additive: bool):
    from ...gaussian_splatting_chol.implemented.plane_splat import footprint_sum
    return footprint_sum(w, w0, peak, a, b, d, c, additive)


try:
    _splat_chunk_fast = torch.compile(_splat_chunk, dynamic=True)
except Exception:                                # pragma: no cover
    _splat_chunk_fast = _splat_chunk


def _render_splat(grid: Tensor, x: Tensor, Sigma: Tensor, amp: Tensor, feat: Tensor,
                  compiled: bool = True) -> Tensor:
    """One subject's parallel slices, grid (V, H, W, 3) pixel positions (canonical units), from its Gaussians --
    centres x (K, 3), covariances Sigma (K, 3, 3) and amplitudes amp (K,) as seen through the slice profile
    (params_to_state), feat (K,) in [-1, 1] -- every Gaussian splatted onto every slice: (V * H * W,) in [-1, 1].
    The planes are spanned by an orthonormal basis of the slice with the largest pixel step (padded slices are
    zeros) through each slice's centre pixel; a pixel's coordinates are its position projected onto that basis
    (the resized grids are not exactly affine in the pixel index at their borders)."""
    from torch.utils.checkpoint import checkpoint
    from ...gaussian_splatting_chol.implemented.plane_splat import plane_footprints
    V, H, W, _ = grid.shape
    with torch.autocast(grid.device.type, enabled=False):
        g = grid.float()
        u = g[:, 1, 0] - g[:, 0, 0]; v = g[:, 0, 1] - g[:, 0, 0]
        i = (u.norm(dim=-1) * v.norm(dim=-1)).argmax()
        # A subject whose slices are all padding (zero grids: e.g. no held-out slice in this batch) has no plane;
        # any orthonormal basis then gives a finite render the mask discards. A zero basis would make the 2 x 2
        # inverses of plane_footprints 0 / 0, and NaN x mask 0 is still NaN in the loss.
        ok = (u[i].norm() * v[i].norm()) > 0
        ui = torch.where(ok, u[i], g.new_tensor([1.0, 0.0, 0.0]))
        vi = torch.where(ok, v[i], g.new_tensor([0.0, 1.0, 0.0]))
        e1 = ui / ui.norm().clamp_min(1e-12)
        e2 = vi - (vi * e1).sum() * e1
        e2 = e2 / e2.norm().clamp_min(1e-12)
        Bm = torch.stack([e1, e2], 1)                                               # (3, 2) orthonormal
        origins = g[:, H // 2, W // 2]                                              # (V, 3)
        rel = g.reshape(V, H * W, 3) - origins[:, None]
        w = torch.stack([(rel * e1).sum(-1), (rel * e2).sum(-1)], -1)               # (V, H*W, 2)
        S = Sigma.float()
        P2 = torch.cholesky_inverse(torch.linalg.cholesky(S))
        P2 = 0.5 * (P2 + P2.transpose(-1, -2))
        w0, peak, a, b, d = plane_footprints(P2, x.float(), Bm, origins, amp.float())
        c = ((feat.float() + 1.0) * 0.5)[None]                                      # intensities in [0, 1]
        a, b, d = a[None], b[None], d[None]
        f = _splat_chunk_fast if compiled else _splat_chunk
        add = LAYOUT['additive']
        m, G = H * W, x.shape[0]
        out = []
        if m * G <= SPLAT_BUDGET:
            n = max(1, SPLAT_BUDGET // (m * G))
            for s in range(0, V, n):
                out.append(checkpoint(f, w[s:s + n], w0[s:s + n], peak[s:s + n], a, b, d, c, add,
                                      use_reentrant=False))
            out = torch.cat(out)
        else:
            n = max(1, SPLAT_BUDGET // G)
            for k in range(V):
                out.append(torch.cat([checkpoint(f, w[k:k + 1, s:s + n], w0[k:k + 1], peak[k:k + 1], a, b, d, c,
                                                 add, use_reentrant=False) for s in range(0, m, n)], 1))
            out = torch.cat(out)
        return (2.0 * out - 1.0).reshape(-1).to(Sigma.dtype)


# ------------------------------------------------- batched fast path --
# The same render for a batch of subjects at once: every step above gains a leading batch dimension, so one
# call replaces a Python loop of B renders (and its host syncs). Numerically the per-subject path: each
# subject keeps its own PSF, block neighbours and expansion centre. Subjects go through in chunks of
# RENDER_CHUNK, which bounds the transient memory of the neighbour search (~0.4 GB per subject of 13 slices
# of 128 x 128 at K = 1024); the autograd graph a training loss keeps is the same as the loop's.
RENDER_CHUNK = 8
# False: the per-subject loops (the reference; GAUSSGEN_RENDER_BATCHED=0 for a whole run). 'blocks': the
# mixture evaluated per pixel block against the block's candidates (GAUSSGEN_RENDER_BLOCKS=0 for the
# per-pixel gather instead).
BATCHED = {'on': os.environ.get('GAUSSGEN_RENDER_BATCHED', '1') != '0',
           'blocks': os.environ.get('GAUSSGEN_RENDER_BLOCKS', '1') != '0'}


def grid_psf_cov_batched(grid: Tensor) -> Tensor:
    """`grid_psf_cov` per subject: (B, V, H, W, 3) -> (B, 3, 3), without a host sync."""
    u = grid[:, :, 1, 0] - grid[:, :, 0, 0]; v = grid[:, :, 0, 1] - grid[:, :, 0, 0]
    i = (u.norm(dim=-1) * v.norm(dim=-1)).argmax(1)
    b = torch.arange(len(i), device=grid.device)
    u, v = u[b, i].float(), v[b, i].float()
    n = torch.linalg.cross(u, v); n = n / n.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    th = PSF['thickness']
    return (u[:, :, None] * u[:, None] + v[:, :, None] * v[:, None]
            + th * th * n[:, :, None] * n[:, None]) / _FWHM ** 2


def params_to_state_batched(params: Tensor, psf_cov: Tensor | None = None) -> dict[str, Tensor]:
    """`params_to_state` (no slab) for (B, K, C) with a per-subject psf_cov (B, 3, 3)."""
    B, K = params.shape[:2]
    st = params_to_state(params.reshape(B * K, -1))
    x, Sigma = st['x'].reshape(B, K, 3), st['Sigma'].reshape(B, K, 3, 3)
    w, feat = st['w'].reshape(B, K), st['feat'].reshape(B, K, -1)
    if psf_cov is not None:
        Sigma2 = Sigma + psf_cov.to(Sigma.dtype)[:, None]
        w = w * torch.sqrt(torch.linalg.det(Sigma.float()) / torch.linalg.det(Sigma2.float())).clamp_min(1e-12).to(w.dtype)
        Sigma = Sigma2
    return {'x': x, 'Sigma': Sigma, 'w': w, 'feat': feat}


def block_neighbours_batched(grid: Tensor, x: Tensor, block: int = 4, cand: int = 64,
                             k: int = 32) -> Tensor:
    """`block_neighbours` per subject: grid (B, V, H, W, 3), x (B, K, 3) -> (B, V*H*W, k) indices."""
    B, V, H, W, _ = grid.shape
    if H % block or W % block:
        raise ValueError(f'grid {H}x{W} not divisible by block {block}')
    nb_h, nb_w = H // block, W // block
    cen = grid.reshape(B, V, nb_h, block, nb_w, block, 3).mean((3, 5)).reshape(B, -1, 3)
    d = torch.cdist(cen.to(torch.bfloat16), x.to(torch.bfloat16))
    cidx = d.topk(min(cand, x.shape[1]), dim=-1, largest=False).indices          # (B, nb, cand)
    dev = grid.device
    bid = (torch.arange(V, device=dev)[:, None, None] * nb_h * nb_w
           + (torch.arange(H, device=dev)[None, :, None] // block) * nb_w
           + torch.arange(W, device=dev)[None, None, :] // block).reshape(-1)
    cand_px = cidx[:, bid]                                                      # (B, P, cand)
    q = grid.reshape(B, -1, 3)
    bi = torch.arange(B, device=dev)[:, None, None]
    d = (x[bi, cand_px] - q[:, :, None]).square().sum(-1)
    return cand_px.gather(2, d.topk(min(k, cand_px.shape[2]), dim=2, largest=False).indices)


def _mixture_at_batched(q, x, Sigma, w, feat, idx, additive: bool = False):
    """`_mixture_at` per subject: q (B, P, 3), x (B, K, 3), Sigma (B, K, 3, 3), w / feat (B, K),
    idx (B, P, k) -> (B, P)."""
    B, K = x.shape[:2]
    c0 = q.mean(1, keepdim=True).detach()
    Wq = _quad_coeffs((x - c0).reshape(-1, 3), Sigma.reshape(-1, 3, 3)).reshape(B, K, 10)
    bi = torch.arange(B, device=q.device)[:, None, None]
    maha = (_monomials(q - c0)[:, :, None, :] * Wq[bi, idx]).sum(-1)
    g = w[bi, idx] * torch.exp(-0.5 * maha.clamp_min(0))
    return _combine(g, feat[bi, idx], additive)


try:
    _mixture_at_batched_fast = torch.compile(_mixture_at_batched, dynamic=True)
except Exception:                                # pragma: no cover
    _mixture_at_batched_fast = _mixture_at_batched


def render_grid_batched(params: Tensor, grid: Tensor, block: int = 4, cand: int = 64, k_neigh: int = 32,
                        compiled: bool = True, chunk: int | None = None) -> Tensor:
    """`render_grid` (no slab) for a batch: params (B, K, C), grid (B, V, H, W, 3) -> (B, V*H*W)."""
    chunk = chunk or RENDER_CHUNK
    out = []
    for s in range(0, params.shape[0], chunk):
        p, g = params[s:s + chunk], grid[s:s + chunk]
        st = params_to_state_batched(p, grid_psf_cov_batched(g) if PSF['on'] else None)
        if RENDER['method'] == 'splat':
            out.append(torch.stack([_render_splat(g[b], st['x'][b], st['Sigma'][b], st['w'][b],
                                                  st['feat'][b, :, 0], compiled) for b in range(len(p))]))
            continue
        if BATCHED['blocks']:
            out.append(_render_blocks(g, st, block, cand, k_neigh, compiled))
            continue
        f = _mixture_at_batched_fast if compiled else _mixture_at_batched
        idx = block_neighbours_batched(g, st['x'].detach(), block, cand, k_neigh)
        out.append(f(g.reshape(g.shape[0], -1, 3), st['x'], st['Sigma'], st['w'], st['feat'][..., 0], idx,
                     LAYOUT['additive']))
    return torch.cat(out)


def _mixture_blocks(qb, c0, x, Sigma, w, feat, cidx, keep, additive: bool = False):
    """`_mixture_at_batched` with the neighbours gathered once per pixel block: qb (B, nb, bb, 3) the pixels
    of each block, c0 (B, 1, 3) the expansion centre, cidx (B, nb, cand) the block's candidates, keep
    (B, nb, bb, cand) each pixel's k nearest among them -> (B, nb, bb). The gather (and the scatter of its
    backward) touches nb * cand rows instead of P * k."""
    B, K = x.shape[:2]
    Wq = _quad_coeffs((x - c0).reshape(-1, 3), Sigma.reshape(-1, 3, 3)).reshape(B, K, 10)
    bi = torch.arange(B, device=qb.device)[:, None, None]
    Wc, wc, fc = Wq[bi, cidx], w[bi, cidx], feat[bi, cidx]                      # (B, nb, cand[, 10])
    maha = (_monomials(qb - c0[:, :, None])[:, :, :, None, :] * Wc[:, :, None]).sum(-1)
    g = keep * wc[:, :, None] * torch.exp(-0.5 * maha.clamp_min(0))
    return _combine(g, fc[:, :, None], additive)


try:
    _mixture_blocks_fast = torch.compile(_mixture_blocks, dynamic=True)
except Exception:                                # pragma: no cover
    _mixture_blocks_fast = _mixture_blocks


def _render_blocks(grid: Tensor, st: dict, block: int, cand: int, k: int, compiled: bool) -> Tensor:
    """One chunk of `render_grid_batched` through `_mixture_blocks`; the same neighbours as
    `block_neighbours_batched` (each pixel's k nearest centres among its block's cand nearest)."""
    B, V, H, W, _ = grid.shape
    if H % block or W % block:
        raise ValueError(f'grid {H}x{W} not divisible by block {block}')
    nh, nw = H // block, W // block
    qb = (grid.reshape(B, V, nh, block, nw, block, 3).permute(0, 1, 2, 4, 3, 5, 6)
          .reshape(B, V * nh * nw, block * block, 3))
    x = st['x']
    with torch.no_grad():
        xd = x.detach()
        cand = min(cand, x.shape[1])
        d = torch.cdist(qb.mean(2).to(torch.bfloat16), xd.to(torch.bfloat16))
        cidx = d.topk(cand, dim=-1, largest=False).indices                       # (B, nb, cand)
        bi = torch.arange(B, device=grid.device)[:, None, None]
        dp = (qb[:, :, :, None] - xd[bi, cidx][:, :, None]).square().sum(-1)      # (B, nb, bb, cand)
        keep = torch.zeros_like(dp).scatter_(-1, dp.topk(min(k, cand), dim=-1, largest=False).indices, 1.0)
        c0 = grid.reshape(B, -1, 3).mean(1, keepdim=True)
    f = _mixture_blocks_fast if compiled else _mixture_blocks
    out = f(qb, c0, x, st['Sigma'], st['w'], st['feat'][..., 0], cidx, keep.to(x.dtype), LAYOUT['additive'])
    return (out.reshape(B, V, nh, nw, block, block).permute(0, 1, 2, 4, 3, 5).reshape(B, V * H * W))


def slice_l1_batched(params: Tensor, geometry: Tensor, slices: Tensor, valid: Tensor | None = None,
                     region: Tensor | None = None, chunk: int | None = None, return_render: bool = False):
    """`slice_l1` (no slab) for a batch: params (B, K, C), geometry (B, V, 7, H, W), slices (B, V, 1, H, W),
    valid (B, V), region (B, V, 1, H, W) -> (B,) losses. Padded slices are rendered and weighted 0 instead of
    dropped, which gives the per-subject result; a subject without a valid slice gets 0. return_render: also the
    render (B, V, H, W) in [-1, 1], for further losses on the same render."""
    B, V, _, H, W = geometry.shape
    grid = geometry[:, :, 0:3].permute(0, 1, 3, 4, 2).contiguous().to(params.device, params.dtype)
    target = slices[:, :, 0].reshape(B, -1).to(params.device, params.dtype) * 2.0 - 1.0
    wt = None
    if valid is not None:
        wt = valid.to(params.device, params.dtype)[:, :, None].expand(B, V, H * W).reshape(B, -1)
    if region is not None:
        r = region[:, :, 0].reshape(B, -1).to(params.device, params.dtype)
        wt = r if wt is None else wt * r
    pred = render_grid_batched(params, grid, chunk=chunk)
    err = (pred - target).abs()
    loss = err.mean(1) if wt is None else (err * wt).sum(1) / wt.sum(1).clamp_min(1.0)
    return (loss, pred.view(B, V, H, W)) if return_render else loss


def slice_l1(params: Tensor, geometry: Tensor, slices: Tensor, valid: Tensor | None = None,
             thickness=None, normal=None, region: Tensor | None = None) -> Tensor:
    """Differentiable L1 between `params` (K, >=12, physical units) rendered at
    the pixels of the given slices and their measured intensity.

    geometry (V, 7, H, W) with channels 0:3 the pixel positions; slices
    (V, 1, H, W) in [0, 1] (converted to the primitives' [-1, 1]); valid (V,)
    marks real (non-padded) slices; region (V, 1, H, W) restricts the loss to
    those pixels (world data: the SAX region the fits saw). Uses the
    shared-neighbour fast path.
    """
    if valid is not None:
        if not bool(valid.any()):
            return params.sum() * 0.0
        geometry, slices = geometry[valid], slices[valid]
        region = region[valid] if region is not None else None
    grid = geometry[:, 0:3].permute(0, 2, 3, 1).contiguous().to(params.device, params.dtype)
    target = slices[:, 0].reshape(-1).to(params.device, params.dtype) * 2.0 - 1.0
    pred = render_grid(params, grid, thickness, normal)
    err = (pred - target).abs()
    if region is None:
        return err.mean()
    r = region[:, 0].reshape(-1).to(err.device, err.dtype)
    return (err * r).sum() / r.sum().clamp_min(1.0)


def photometric_loss(pred: Tensor, target: Tensor, weight: Tensor | None = None) -> Tensor:
    """L1, matching the fitting objective so R_Seen and the fit agree. `weight`
    (same shape, 0/1) drops pixels of padded, non-acquired slices."""
    if weight is None:
        return (pred - target).abs().mean()
    return ((pred - target).abs() * weight).sum() / weight.sum().clamp_min(1.0)


class SliceRenderer:
    """The `renderer` a `Guidance` expects, backed by MR slice geometry.

    Holds the observed slices for one batch: where their pixels sit in the
    cardiac frame, what intensity was measured there, and the slab thickness.
    """

    def __init__(self, coords: Tensor, target: Tensor, thickness=None,
                 normal: Tensor | None = None, k_neigh: int = 32,
                 max_points: int = 20_000, seed: int = 0, grid_shape=None,
                 weight: Tensor | None = None):
        """
        Args:
            coords:    (B, Q, 3) cardiac-frame positions of observed pixels.
            target:    (B, Q) measured intensity there.
            max_points: subsample per call. A full stack is ~1.8e5 pixels and
                the gradient is a conditioning signal, not the training loss --
                a subsample of it is as informative and far cheaper, since this
                runs at *every* denoising step.
        """
        self.coords, self.target = coords, target
        self.thickness, self.normal = thickness, normal
        # (V, H, W) when the pixels are full slice grids: enables the exact fast
        # path (block neighbours, all pixels); max_points is then ignored.
        self.grid_shape = grid_shape
        self.weight = weight                            # (B, Q) 0/1, padded slices = 0
        self.k_neigh, self.max_points = k_neigh, max_points
        self.gen = torch.Generator(device='cpu').manual_seed(seed)

    def _subsample(self, b: int, device=None, dtype=None):
        """Slice pixels for element `b`, moved to wherever the parameters live.

        The batch arrives on CPU from the dataloader while `z_t` is already on
        the GPU, so the move happens here rather than being the caller's problem.
        Only the subsample is transferred, which is the point of capping it.
        """
        q = self.coords.shape[1]
        if self.max_points and q > self.max_points:
            idx = torch.randint(0, q, (self.max_points,), generator=self.gen)
            c, t = self.coords[b, idx], self.target[b, idx]
        else:
            c, t = self.coords[b], self.target[b]
        if device is not None:
            c, t = c.to(device, dtype), t.to(device, dtype)
        return c, t

    def loss_and_grad(self, params: Tensor, b: int = 0, need_grad: bool = True):
        """R_Seen and grad_z R_Seen for one batch element.

        The gradient is detached before it is returned: Sec. 3.3 describes it as
        a conditioning signal fed *back into* the model, not a path the flow
        matching loss should backpropagate through a second time.
        """
        if self.grid_shape is not None:                 # exact fast path, all pixels
            grid = self.coords[b].to(params.device, params.dtype).reshape(*self.grid_shape, 3)
            target = self.target[b].to(params.device, params.dtype)
            wt = None if self.weight is None else self.weight[b].to(params.device, params.dtype)
            if not need_grad:
                with torch.no_grad():
                    pred = render_grid(params, grid, self.thickness, self.normal, k_neigh=self.k_neigh)
                    return photometric_loss(pred, target, wt), None
            p = params.detach().requires_grad_(True)
            pred = render_grid(p, grid, self.thickness, self.normal, k_neigh=self.k_neigh)
            loss = photometric_loss(pred, target, wt)
            grad, = torch.autograd.grad(loss, p, create_graph=False)
            return loss.detach(), grad.detach()
        if PSF['on']:
            raise NotImplementedError('the PSF forward model needs full slice grids (fast path)')
        coords, target = self._subsample(b, params.device, params.dtype)
        if not need_grad:
            with torch.no_grad():
                pred = render_slices(params, coords, self.thickness,
                                     self.normal, self.k_neigh)
                return photometric_loss(pred, target), None
        p = params.detach().requires_grad_(True)
        pred = render_slices(p, coords, self.thickness, self.normal, self.k_neigh)
        loss = photometric_loss(pred, target)
        grad, = torch.autograd.grad(loss, p, create_graph=False)
        return loss.detach(), grad.detach()

    @torch.no_grad()
    def batch_grad(self, params: Tensor, normaliser=None) -> Tensor:
        """(B, K, 12) gradients for a whole batch, in the denoiser's space.

        `normaliser.denormalise` maps the denoiser's standardised parameters to
        physical units before rendering; the chain rule then puts the gradient
        back, which is just multiplication by the per-channel std.
        """
        if self.grid_shape is not None and self.thickness is None and BATCHED['on']:
            return self._batch_grad_grid(params, normaliser)
        out = []
        for b in range(params.shape[0]):
            p = params[b]
            with torch.enable_grad():
                phys = normaliser.denormalise(p) if normaliser is not None else p
                _, g = self.loss_and_grad(phys, b=b, need_grad=True)
            if g is not None and normaliser is not None:
                g = g * normaliser.std.to(g.device)
            out.append(torch.zeros_like(p) if g is None else g)
        return torch.stack(out)

    @torch.no_grad()
    def _batch_grad_grid(self, params: Tensor, normaliser=None) -> Tensor:
        """`batch_grad` on full slice grids, chunks of subjects rendered together: the losses are per subject,
        so the gradient of their sum is each subject's own."""
        B = params.shape[0]
        out = []
        for s in range(0, B, RENDER_CHUNK):
            p = params[s:s + RENDER_CHUNK]
            phys = normaliser.denormalise(p) if normaliser is not None else p
            n = phys.shape[0]
            grid = self.coords[s:s + n].to(phys.device, phys.dtype).reshape(n, *self.grid_shape, 3)
            target = self.target[s:s + n].to(phys.device, phys.dtype)
            wt = None if self.weight is None else self.weight[s:s + n].to(phys.device, phys.dtype)
            with torch.enable_grad():
                q = phys.detach().requires_grad_(True)
                err = (render_grid_batched(q, grid, k_neigh=self.k_neigh, chunk=n) - target).abs()
                loss = err.mean(1) if wt is None else (err * wt).sum(1) / wt.sum(1).clamp_min(1.0)
                g, = torch.autograd.grad(loss.sum(), q)
            if normaliser is not None:
                g = g * normaliser.std.to(g.device)
            out.append(g.detach())
        return torch.cat(out)


# --------------------------------------------------------------------------- #
# Guidance
# --------------------------------------------------------------------------- #

class CardiacGuidance:
    """`flow.guidance.Guidance` with the MR slice renderer in place of gsplat.

    Mirrors the paper's interface exactly -- `predict` returns
    `(zhat_1, grad_seen)` and the sampler applies the extra Euler term -- so
    `euler_sample` needs no cardiac special-casing. The paper-faithful
    `Guidance` is left untouched.

    The gradient is w.r.t. R_Seen only, i.e. the *observed* slices. Held-out
    planes are supervision, not something the sampler may steer toward; using
    them here would be evaluating on data the sampler had already consumed.
    """

    def __init__(self, cfg, renderer: 'SliceRenderer | None' = None,
                 normaliser=None, use_cfg: bool = True):
        self.cfg = cfg
        self.renderer = renderer
        self.normaliser = normaliser
        self.use_cfg = use_cfg

    def _cfg_predict(self, denoiser, z, t, image_tokens, render_grad):
        cond = denoiser(z, t, image_tokens, render_grad)
        if not self.use_cfg or self.cfg.cfg_scale == 1.0 or image_tokens is None:
            return cond
        uncond = denoiser(z, t, None, render_grad)
        return uncond + self.cfg.cfg_scale * (cond - uncond)

    def predict(self, denoiser, z, t, image_tokens):
        grad = None
        if self.renderer is not None and self.cfg.concat_render_grad:
            # fp32 and outside autocast, as training computes it: under bf16 the
            # covariance inverses (chol layout) and the gradient lose too much.
            with torch.autocast('cuda', enabled=False), torch.enable_grad():
                grad = self.renderer.batch_grad(z.float(), normaliser=self.normaliser)
        zhat1 = self._cfg_predict(denoiser, z, t, image_tokens, grad)
        return zhat1, grad


def renderer_from_batch(batch, thickness=None, k_neigh: int = 32,
                        max_points: int = 20_000, seed: int = 0,
                        slab: bool = False, fast: bool = True) -> SliceRenderer:
    """Build a `SliceRenderer` from a `CardiacSparseDataset` batch.

    The dataset already carries everything needed: `geometry[:, :, 0:3]` is each
    pixel's position in the cardiac frame, `geometry[:, :, 3:6]` the slice
    normal, `geometry[:, :, 6]` the thickness, and `slices` the measured
    intensity. No extra loading.
    """
    geo, img = batch['geometry'], batch['slices']         # (B,V,7,H,W), (B,V,1,H,W)
    B, V, _, H, W = geo.shape
    coords = geo[:, :, 0:3].permute(0, 1, 3, 4, 2).reshape(B, -1, 3)
    # Slices arrive in [0, 1] (the conditioner's convention); the primitives were
    # fit to [-1, 1]. Comparing them unconverted biases every gradient.
    target = img[:, :, 0].reshape(B, -1) * 2.0 - 1.0
    normal = geo[0, 0, 3:6, 0, 0]
    # The measurement model must match the one the targets were fit with: the
    # current targets sampled each slice at its centre plane (no slab); targets
    # fit with slice profiles (joint fit, mode E) want slab=True.
    if not slab:
        thickness = None
    elif thickness is None:
        thickness = float(geo[0, 0, 6].mean())
    weight = None
    if 'mask' in batch and not bool(batch['mask'].all()):
        weight = batch['mask'][:, :, None].float().expand(B, V, H * W).reshape(B, -1)
    if 'region' in batch:                     # world data: the fits only saw the SAX region
        r = batch['region'].reshape(B, -1).float().to(target.device)
        weight = r if weight is None else weight.to(r.device) * r
    return SliceRenderer(coords, target, thickness=thickness, normal=normal,
                         k_neigh=k_neigh, max_points=max_points, seed=seed,
                         grid_shape=(V, H, W) if fast and H % 4 == 0 and W % 4 == 0 else None,
                         weight=weight)
