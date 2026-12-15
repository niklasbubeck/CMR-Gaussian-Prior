"""
Neighbourhood-restricted evaluation of the Gaussian mixture.

`Gaussian3D.evaluate` is dense over all K primitives, which its own
docstring flags as impractical: at Q ~ 1.2e6 voxels and K = 8e3 that is 1e10
Mahalanobis terms, each with a 3x3 triangular solve. This module restricts each
query to its `k_neigh` nearest primitives.

The neighbour search runs under `no_grad` -- indices carry no gradient, and
keeping the (chunk, K) distance matrix in the autograd graph is what would
actually exhaust memory. Gathering afterwards restores gradients to the
primitive parameters. This makes neighbour assignment piecewise constant in
`mu`, exactly as tile assignment is in 3D Gaussian splatting.

Features are intensity only (`n_channels = 1`).
"""

from __future__ import annotations

import torch
from torch import Tensor

# Cap on the neighbour-search distance matrix, in elements. Chunk size is
# derived from this so memory stays flat as K grows.
_MAX_PAIRWISE = 4e7


# --------------------------------------------------------------------------- #
# Neighbour search
# --------------------------------------------------------------------------- #

@torch.no_grad()
def knn_indices(query: Tensor, x: Tensor, k_neigh: int, chunk: int | None = None,
                search_dtype: torch.dtype | None = None) -> Tensor:
    """(Q, 3), (K, 3) -> (Q, k) indices of the nearest primitive centres.

    `search_dtype` runs the distance matrix in a narrower type. The search
    emits *indices*, which are then used to gather full-precision parameters,
    so the only thing at risk is the ordering of near-ties at the k-th
    position -- and under a smooth normalised mixture, swapping the 32nd
    neighbour for the 33rd at nearly equal distance changes the output
    negligibly. The distance matrix is the dominant memory traffic here
    (20k x 8k = 655 MB in fp32), and this stage is bandwidth-bound, so
    halving its width is close to a straight win.
    """
    K = x.shape[0]
    k = min(k_neigh, K)
    if chunk is None:
        chunk = max(256, int(_MAX_PAIRWISE // max(K, 1)))
    q_s = query if search_dtype is None else query.to(search_dtype)
    x_s = x if search_dtype is None else x.to(search_dtype)
    out = torch.empty(query.shape[0], k, dtype=torch.long, device=query.device)
    for s in range(0, query.shape[0], chunk):
        d = torch.cdist(q_s[s:s + chunk], x_s)
        out[s:s + chunk] = d.topk(k, dim=-1, largest=False).indices
    return out


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #

def evaluate_knn(query: Tensor, x: Tensor, Sigma: Tensor, w: Tensor, feat: Tensor,
                 k_neigh: int = 32, eps: float = 1e-8,
                 idx: Tensor | None = None, normalise: bool = True) -> Tensor:
    """Mixture intensity over the nearest primitives.

    normalise=True: Nadaraya-Watson (partition of unity), sum w g f / sum w g.
    normalise=False: the plain additive sum, sum w g f -- zero far from every
    primitive, and every neighbour cut off by the kNN truncation is missing
    from the sum rather than renormalised away.

    Args:
        query: (Q, 3) points in normalised cardiac coordinates.
        x:     (K, 3) primitive centres.
        Sigma: (K, 3, 3) covariances.
        w:     (K,) mixture weights.
        feat:  (K, C) features (intensity).
        idx:   (Q, k) precomputed neighbours; recomputed if omitted.

    Returns:
        (Q, C) mixture output.
    """
    if idx is None:
        idx = knn_indices(query, x.detach(), k_neigh)

    eye = torch.eye(3, device=x.device, dtype=x.dtype)
    L = torch.linalg.cholesky(Sigma + eps * eye)          # (K, 3, 3)

    diff = (query[:, None, :] - x[idx])[..., None]        # (Q, k, 3, 1)
    sol = torch.linalg.solve_triangular(L[idx], diff, upper=False)
    maha = (sol[..., 0] ** 2).sum(-1)                     # (Q, k)

    g = w[idx] * torch.exp(-0.5 * maha)                   # (Q, k)
    num = (g[..., None] * feat[idx]).sum(dim=1)           # (Q, C)
    if not normalise:
        return num
    return num / (g.sum(dim=1, keepdim=True) + eps)


def evaluate_chunked(query: Tensor, x: Tensor, Sigma: Tensor, w: Tensor, feat: Tensor,
                     k_neigh: int = 32, chunk: int = 65536) -> Tensor:
    """`evaluate_knn` over a large query set, without gradients."""
    outs = []
    for s in range(0, query.shape[0], chunk):
        q = query[s:s + chunk]
        outs.append(evaluate_knn(q, x, Sigma, w, feat, k_neigh=k_neigh))
    return torch.cat(outs, dim=0)


# --------------------------------------------------------------------------- #
# Scattering back to a voxel grid
# --------------------------------------------------------------------------- #

def scatter_to_volume(values: Tensor, ijk: Tensor, shape: tuple[int, int, int],
                      fill: float = 0.0) -> Tensor:
    """(Q,) or (Q, C) values at voxel indices `ijk` -> a dense volume."""
    if values.dim() == 1:
        vol = torch.full(shape, fill, dtype=values.dtype, device=values.device)
        vol[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = values
        return vol
    C = values.shape[1]
    vol = torch.full((*shape, C), fill, dtype=values.dtype, device=values.device)
    vol[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = values
    return vol
