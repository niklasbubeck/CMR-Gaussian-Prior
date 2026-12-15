"""
Exact k-nearest-neighbour search in plain PyTorch, with the interface of the original FAISS indexes
(gaussian_fitting.knn: build(points), query(coords), query_via_chunks(coords)). The fallback of fit_stack when GPU
FAISS is not available (knn_type 'torch'; e.g. Windows, where faiss ships CPU-only) -- exact, so at least as accurate
as the approximate Voronoi indexes, but O(M x N): fine for the 1-4k Gaussians of a SAX stack, slower than the
structured index for large N.
"""
from __future__ import annotations

import torch


class TorchKNN:
    def __init__(self, k: int, dim: int = 3, device: torch.device | str = "cuda", chunk: int = 65536, **_):
        self.k, self.dim, self.device, self.chunk = int(k), int(dim), torch.device(device), int(chunk)
        self.points = None

    @torch.no_grad()
    def build(self, target_points: torch.Tensor) -> None:
        self.points = target_points.detach().float().to(self.device)

    @torch.no_grad()
    def query(self, query_coords: torch.Tensor) -> torch.Tensor:
        """(M, dim) -> (M, k) int64 indices of the nearest built points (ascending distance)."""
        k = min(self.k, len(self.points))
        return torch.cdist(query_coords.float().to(self.device), self.points).topk(k, largest=False).indices

    @torch.no_grad()
    def query_via_chunks(self, query_coords: torch.Tensor, batch_size: int | None = None) -> torch.Tensor:
        step = min(int(batch_size or self.chunk), self.chunk)    # a (step x N) distance matrix per chunk
        return torch.cat([self.query(query_coords[i:i + step]) for i in range(0, len(query_coords), step)])
