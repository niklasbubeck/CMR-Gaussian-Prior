"""
The original `GaussianIntensityField` (gaussian_fitting.gaussian_representation) with three additions, each behind
a switch; with `use_psf=False, additive=False` the forward pass is the original one, unchanged.

  * World coordinates. `initialize_parameters_from_stack` is the original `initialize_parameters_from_image`,
    step for step, with the voxel grid mapped through the stack's affine (voxel -> world mm): seeds are placed at
    the world positions of the sampled voxels, and the image gradient -- which the original takes per voxel index,
    i.e. in its coordinate space -- is taken in world space (chain rule, d/dx = A^-T d/dijk) so that the
    anisotropy follows the image edges in the coordinates the Gaussians live in.
  * use_psf: the slice-profile PSF of the repository's shared convention (cardiac_eval.psf: Gaussian, FWHM one
    pixel in-plane and the slice thickness along the normal), applied analytically -- no Monte Carlo samples: a
    Gaussian seen through a Gaussian PSF is again a Gaussian, Sigma' = P^-1 + Sigma_PSF, amplitude
    sqrt(det Sigma / det Sigma'), evaluated with P' = Sigma'^-1.
  * additive: the plain sum of amplitude x intensity ('additive') instead of the normalised mixture ('pou',
    partition of unity: the weights of a point's neighbours sum to one).
  * region: `initialize_parameters_from_stack` can restrict the seeds to a voxel mask (e.g. SAX_region), the
    sampling probability being zero outside it.
  * initialize_parameters_additive: the initialisation of the additive mode -- seeds where the image is bright,
    amplitudes solved for the plain sum (non-negative least squares) instead of copied from the image.
  * initialize_parameters_random: a random initialisation (means uniform in the region's volume, isotropic shapes
    with optional random off-diagonal terms, intensities uniform in the image's range), against the image-based ones.
  * render_points (LEGACY evaluation, render.py method 'knn'): the field at any world points -- exact k nearest
    Gaussians -- through any plane's slice profile (a long-axis view has its own thickness and normal). The default
    evaluation splats every Gaussian onto each plane instead (render.py, plane_splat.py).
"""

from __future__ import annotations

import time

import faiss
import numpy as np
import torch

from gaussian_fitting.gaussian_representation import GaussianIntensityField, fused_mahalanobis_distance_nd


def sym3_inv_det(A: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Inverse and determinant of symmetric 3 x 3 matrices (N, 3, 3) by the adjugate (rows of adj A = cross
    products of the rows of A): elementwise, no linalg kernels, no synchronisation. For well-conditioned A (here
    Sigma + PSF covariance, whose eigenvalues are bounded below by the PSF's)."""
    r0, r1, r2 = A[:, 0], A[:, 1], A[:, 2]
    c0, c1, c2 = torch.cross(r1, r2, dim=-1), torch.cross(r2, r0, dim=-1), torch.cross(r0, r1, dim=-1)
    det = (r0 * c0).sum(-1)
    return torch.stack([c0, c1, c2], 1) / det[:, None, None], det


def psf_observed(L: torch.Tensor, C: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A Gaussian with precision P = L L^T (L (N, 3, 3) lower triangular, positive diagonal) seen through a Gaussian
    slice profile of covariance C (3, 3): (precision P' = (P^-1 + C)^-1, amplitude sqrt(det Sigma / det Sigma'), P).

    Closed form: L^-1 is written out (lower triangular), Sigma = P^-1 = L^-T L^-1 is one batched product (better
    conditioned than inverting P itself for needle-like Gaussians), det P = (l00 l11 l22)^2 exactly, and Sigma' =
    Sigma + C (well conditioned) is inverted by its adjugate. In float64 (cheap for N <= ~10^4 tiny matrices): fp32
    loses the adjugate to cancellation for needle-like Gaussians (sigma ratios >~ 10^3); results in L's dtype."""
    dtype, L = L.dtype, L.double()
    C = C.double()
    d0, d1, d2 = L[:, 0, 0], L[:, 1, 1], L[:, 2, 2]
    a, b, c = L[:, 1, 0], L[:, 2, 0], L[:, 2, 1]
    i0, i1, i2 = d0.reciprocal(), d1.reciprocal(), d2.reciprocal()
    z = torch.zeros_like(d0)
    M = torch.stack([i0, z, z,
                     -a * i0 * i1, i1, z,
                     (a * c - b * d1) * i0 * i1 * i2, -c * i1 * i2, i2], -1).view(-1, 3, 3)    # L^-1
    Sigma2 = M.transpose(1, 2) @ M + C
    P2, det2 = sym3_inv_det(Sigma2)
    amp = (i0 * i1 * i2) * det2.clamp_min(1e-300).rsqrt()                 # sqrt(1 / (det P det Sigma'))
    return P2.to(dtype), amp.to(dtype), (L @ L.transpose(1, 2)).to(dtype)


class SAXGaussianIntensityField(GaussianIntensityField):

    def __init__(self, *args, use_psf: bool = False, psf_cov: torch.Tensor | None = None, additive: bool = False,
                 **kwargs):
        super().__init__(*args, **kwargs)
        if use_psf and psf_cov is None:
            raise ValueError('use_psf needs psf_cov')
        self.use_psf, self.additive = bool(use_psf), bool(additive)
        self.register_buffer('psf_cov', psf_cov.float() if psf_cov is not None else torch.zeros(3, 3))

    # ------------------------------------------------------------- parameters --
    def get_L_matrix(self) -> torch.Tensor:
        """ADDED (speed): the original's lower Cholesky factor of the precision, the same values, built with one stack
        instead of diag_embed + zeros_like + an index_put with tril_indices created on the CPU (a host -> device
        copy and synchronisation on every call). Off-diagonal order as the original's tril_indices(3, 3, -1):
        (1, 0), (2, 0), (2, 1)."""
        if self.D != 3:
            return super().get_L_matrix()
        lo, hi = 1.0 / self.max_spatial_scale, 1.0 / self.min_spatial_scale
        d = lo + (hi - lo) * torch.sigmoid(self.L_diag)
        o = torch.tanh(self.L_offdiag) * hi
        z = torch.zeros_like(d[:, 0])
        return torch.stack([d[:, 0], z, z, o[:, 0], d[:, 1], z, o[:, 1], o[:, 2], d[:, 2]], -1).view(-1, 3, 3)

    # ----------------------------------------------------------------- render --
    compile_psf: bool = False      # ADDED: let torch.compile trace observed() (the closed form); False = eager

    def observed(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        """See _observed. Traced by torch.compile only with compile_psf (else run eagerly)."""
        return self._observed() if self.compile_psf else self._observed_eager()

    @torch.compiler.disable
    def _observed_eager(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        return self._observed()

    def _observed(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Precisions and amplitudes as the scanner sees them (amplitudes None without the PSF). The precision P of
        this call is kept in `self.last_precision` (the step's penalties reuse it instead of rebuilding it).

        With the PSF, in closed form (psf_observed): Sigma = L^-T L^-1 from the triangular inverse of the Cholesky
        factor, Sigma' = Sigma + C, its inverse by the adjugate, amplitude sqrt(det Sigma / det Sigma') with
        det P = prod(diag L)^2 -- elementwise and batched matrix products only, no cuSOLVER / cuBLAS getrf and none of
        torch.linalg's error-checking synchronisations (the former linalg.inv / det version: ~2.3 ms per step).

        Compiled only with compile_psf: under torch.compile (2.9.1) the fp32 linalg inverses / determinants of the
        former version gave non-finite gradients on every step (GradScaler then skips them all); the closed form
        has no linalg call.
        """
        if not self.use_psf:
            P = self.get_precision_matrices()
            self.last_precision = P
            return P, None
        with torch.autocast(self.mus.device.type, enabled=False):     # fp32 throughout
            L = self.get_L_matrix().float()
            P2, amp, P = psf_observed(L, self.psf_cov.float())
            self.last_precision = P
            return P2, amp

    def forward(self, coords: torch.Tensor, top_k_idcs: torch.Tensor) -> torch.Tensor:
        if not self.use_psf and not self.additive:
            return super().forward(coords, top_k_idcs)
        precisions_all, amp = self.observed()
        mus_local = self.mus[top_k_idcs]
        precisions_local = precisions_all[top_k_idcs]
        intensities_local = self.intensities[top_k_idcs]
        x_minus_mu = coords.unsqueeze(1) - mus_local
        inner_term = fused_mahalanobis_distance_nd(precisions_local, x_minus_mu)
        weights = torch.exp(-0.5 * inner_term)
        if amp is not None:
            weights = weights * amp[top_k_idcs]
        if not self.additive:
            weights = weights / (weights.sum(-1, keepdim=True) + 1e-6)
        return torch.sum(weights.unsqueeze(-1) * intensities_local, dim=1)

    @property
    def render_mode(self) -> str:
        """ADDED: 'additive' (plain sum) or 'pou' (partition of unity: the normalised mixture)."""
        return 'additive' if self.additive else 'pou'

    @torch.no_grad()
    def render_points(self, points: torch.Tensor, psf_cov: torch.Tensor | None = None, k: int | None = None,
                      chunk: int | None = None) -> torch.Tensor:
        """ADDED (LEGACY evaluation, render.py method 'knn'): the field at world points (M, 3) mm -> (M, out_dim),
        from each point's exact k nearest Gaussians (torch.cdist; default render.LEGACY_K), seen through psf_cov -- a
        plane's slice profile as a (3, 3) world-mm covariance (cardiac_eval.psf.PSF.covariance_mm), None: point
        samples -- as a partition of unity or a plain sum (this field's render mode). fp32, never compiled;
        independent of the training neighbour index."""
        from .render import LEGACY_K, render_points          # the knn evaluation renderer (also of GaussianSet)
        return render_points(self.mus, self.get_precision_matrices(), self.intensities, points, psf_cov,
                             LEGACY_K if k is None else k, self.additive, chunk)

    # ------------------------------------------------------------- initialise --
    def initialize_parameters_additive(self, image: torch.Tensor, affine: torch.Tensor,
                                       region: torch.Tensor | None = None, iters: int = 10, k: int = 32,
                                       alpha_grad: float = 0.7, chunk: int = 32768) -> None:
        """ADDED: the initialisation for the additive render mode (a plain sum over a black background).

        The original initialisation is made for the partition of unity: seeds everywhere (also in dark tissue, which
        a normalised mixture has to represent with dark Gaussians) and every Gaussian's intensity = the image value
        at its centre -- summed over ~k overlapping neighbours instead of averaged, that is far too bright. Here:

          * seeds: sampling probability proportional to the image intensity -- alpha_grad of it weighted by the
            gradient magnitude (edges of bright structures), the rest plain intensity. Voxels near 0 get (nearly) no
            Gaussians: the sum of nothing is already black. Scales / anisotropy: as the original, from the seeds'
            neighbour distances and the image gradient.
          * intensities: with that geometry fixed, the non-negative least-squares amplitudes of the additive forward
            model itself (each voxel = the sum of its k nearest Gaussians through the PSF), by `iters` multiplicative
            ISRA updates c <- c * W^T y / (W^T W c), started from the image value at each centre. iters = 0 keeps
            those values. Skipped when the field is not additive (the seeds alone are then the difference).

        Args as initialize_parameters_from_stack; the amplitudes are fitted to the voxels inside `region`.
        """
        device = self.mus.device
        A = affine[:3, :3].to(device=device, dtype=torch.float32)
        t = affine[:3, 3].to(device=device, dtype=torch.float32)
        grads = torch.gradient(image, dim=list(range(1, image.ndim)))
        grad_mag = torch.linalg.norm(torch.stack(grads, dim=-1) @ torch.linalg.inv(A), dim=-1).mean(dim=0)
        img_mag = image.mean(dim=0)
        keep = (region.to(device).bool() if region is not None else torch.ones_like(img_mag, dtype=torch.bool))
        edge = (grad_mag * img_mag * keep).flatten()
        mass = (img_mag * keep).flatten()
        prob = alpha_grad * edge / (edge.sum() + 1e-8) + (1.0 - alpha_grad) * mass / (mass.sum() + 1e-8)
        if int((prob > 0).sum()) < self.num_gaussians:           # fewer bright voxels than Gaussians: fill the region
            prob = prob + keep.flatten() * (1e-6 / prob.numel())
        self.initialize_parameters_from_stack(image, affine, region, seed_prob=prob / prob.sum())
        if not self.additive or iters <= 0:
            return

        start = time.time()
        with torch.no_grad(), torch.autocast(device.type, enabled=False):
            ijk = keep.nonzero().float()
            pts = ijk @ A.T + t                                                    # (M, 3) fitted voxels, world mm
            y = image.permute(*range(1, image.ndim), 0)[keep].float()              # (M, C)
            P, amp = self.observed()
            P, mu = P.float(), self.mus.float()
            k = min(int(k), self.num_gaussians)
            idx, w = [], []
            for i in range(0, len(pts), chunk):                                    # the forward model's weights, once
                x = pts[i:i + chunk]
                j = torch.cdist(x, mu).topk(k, largest=False).indices
                d = x[:, None] - mu[j]
                wj = torch.exp(-0.5 * torch.einsum('mki,mkij,mkj->mk', d, P[j], d))
                idx.append(j); w.append(wj * amp[j] if amp is not None else wj)
            idx, w = torch.cat(idx), torch.cat(w)                                   # (M, k)
            flat = idx.flatten()

            def back(v):                                                           # W^T v: (M, C) -> (N, C)
                return torch.zeros(self.num_gaussians, v.shape[1], device=device).index_add_(
                    0, flat, (w[..., None] * v[:, None]).reshape(-1, v.shape[1]))

            c = self.intensities.float().clamp_min(1e-3)                            # the image value at each centre
            num = back(y)
            mse0 = float(((torch.einsum('mk,mkc->mc', w, c[idx]) - y) ** 2).mean())
            for _ in range(int(iters)):
                den = back(torch.einsum('mk,mkc->mc', w, c[idx]))
                c = torch.where(den > 0, c * num / (den + 1e-12), c).clamp_min(1e-6)
            mse = float(((torch.einsum('mk,mkc->mc', w, c[idx]) - y) ** 2).mean())
            self.raw_intensities.data = torch.where(c > 20, c, torch.log(torch.expm1(c.clamp(max=20)))).to(
                self.raw_intensities.dtype)                                         # softplus^-1
        print(f"Additive amplitudes: {iters} ISRA iterations in {time.time() - start:.2f}s, MSE over the fitted "
              f"voxels {mse0:.4g} -> {mse:.4g}")

    def initialize_parameters_random(self, shape: tuple[int, ...], affine: torch.Tensor,
                                     region: torch.Tensor | None = None,
                                     intensity_range: tuple[float, float] = (0.0, 1.0), scale_factor: float = 1.0,
                                     offdiag: float = 0.0, normalize_additive: bool = True, k: int = 32,
                                     chunk: int = 32768) -> None:
        """ADDED: the random initialisation (--init random): no seeds, shapes or intensities from the image.

          * means: uniform over the region's volume -- a region voxel drawn uniformly (with replacement), plus a
            uniform offset within its cell (+-0.5 voxel along each axis, i.e. also between the slices);
          * shapes: isotropic, sigma = scale_factor x the original's scale (root mean squared distance to the 3
            nearest means), clamped to [min_spatial_scale, max_spatial_scale]; the precision's Cholesky factor L
            gets, below its diagonal 1 / sigma, entries offdiag x N(0, 1) x (1 / sigma) (0: axis-aligned spheres;
            > 0: random anisotropy and orientation);
          * intensities: uniform in intensity_range (the image's range); for the plain sum (additive) with
            normalize_additive divided by the mean summed weight of a voxel's k nearest Gaussians through the PSF
            (from the geometry only), so that the initial rendering stays in that range instead of ~overlap x it.

        Args: shape (X, Y, S) of the stack, affine (4, 4) voxel -> world mm, region optional (X, Y, S) bool mask.
        """
        print("Running random initialization...")
        start = time.time()
        device = self.mus.device
        A = affine[:3, :3].to(device=device, dtype=torch.float32)
        t = affine[:3, 3].to(device=device, dtype=torch.float32)
        shape = tuple(int(s) for s in shape)
        keep = (region.to(device).bool() if region is not None else torch.ones(shape, dtype=torch.bool, device=device))
        cand = keep.flatten().nonzero().squeeze(1)
        pick = cand[torch.randint(len(cand), (self.num_gaussians,), device=device)]
        ijk = torch.stack(torch.unravel_index(pick, shape), dim=-1).float()
        ijk = ijk + torch.rand_like(ijk) - 0.5                                             # uniform within the cell
        mus = ijk @ A.T + t                                                                # voxel index -> world mm
        d2 = torch.cdist(mus, mus).topk(4, largest=False).values[:, 1:] ** 2               # 3 nearest other means
        scale = (float(scale_factor) * d2.mean(1).sqrt()).clamp(min=self.min_spatial_scale,
                                                                max=self.max_spatial_scale)
        lo, hi, eps = 1.0 / self.max_spatial_scale, 1.0 / self.min_spatial_scale, 1e-6
        with torch.no_grad():
            self.mus.data = mus
            d = (1.0 / scale).clamp(lo + eps, hi - eps)
            self.L_diag.data = torch.logit((d[:, None].expand(-1, self.D) - lo) / (hi - lo)).contiguous()
            off = float(offdiag) * torch.randn_like(self.L_offdiag) * d[:, None]           # relative to the diagonal
            self.L_offdiag.data = torch.atanh((off / hi).clamp(-1 + eps, 1 - eps))         # get_L_matrix: tanh(.) x hi
            a, b = (float(v) for v in intensity_range)
            c = a + (b - a) * torch.rand(self.raw_intensities.shape, device=device)
            norm = 1.0
            if self.additive and normalize_additive:             # mean summed weight over the region's voxels
                pts = keep.nonzero().float() @ A.T + t
                P, amp = self.observed()
                P, kk, total = P.float(), min(int(k), self.num_gaussians), 0.0
                for i in range(0, len(pts), chunk):
                    x = pts[i:i + chunk]
                    j = torch.cdist(x, mus).topk(kk, largest=False).indices
                    dx = x[:, None] - mus[j]
                    w = torch.exp(-0.5 * torch.einsum('mki,mkij,mkj->mk', dx, P[j], dx))
                    total += float((w * amp[j] if amp is not None else w).sum())
                norm = max(total / len(pts), 1e-6)
                c = c / norm
            c = c.clamp_min(1e-6)
            self.raw_intensities.data = torch.where(c > 20, c, torch.log(torch.expm1(c.clamp(max=20))))
        print(f"Initialized {self.num_gaussians} Gaussians (random: sigma x{scale_factor:g}, off-diagonal "
              f"{offdiag:g}, intensities U({a:.3g}, {b:.3g}){f' / {norm:.3g}' if norm != 1.0 else ''}) in "
              f"{time.time() - start:.2f}s.")

    def initialize_parameters_from_stack(self, image: torch.Tensor, affine: torch.Tensor,
                                         region: torch.Tensor | None = None,
                                         seed_prob: torch.Tensor | None = None) -> None:
        """The original initialisation in world coordinates.

        Args:
            image:  (C, X, Y, S) intensities, the stack in its NIfTI voxel order.
            affine: (4, 4) voxel -> world (mm) of that stack.
            region: optional (X, Y, S) bool mask: seeds only inside it.
            seed_prob: ADDED, optional flattened (X * Y * S,) sampling probability of the seeds replacing the
                    original's (step 2; initialize_parameters_additive).
        """
        print("Running structure-aware and space-filling initialization...")
        start = time.time()
        device = self.mus.device
        spatial_shape = image.shape[1:]
        D_spat = len(spatial_shape)
        if self.D != D_spat:
            raise ValueError(f"Model spatial dimension ({self.D}) does not match image spatial dimensions ({D_spat}).")
        A = affine[:3, :3].to(device=device, dtype=torch.float32)
        t = affine[:3, 3].to(device=device, dtype=torch.float32)

        # 1. Gradient and Intensity Maps (gradient per voxel index, then into world: row vectors g @ A^-1)
        grads = torch.gradient(image, dim=list(range(1, image.ndim)))
        grad_tensor = torch.stack(grads, dim=-1) @ torch.linalg.inv(A)
        grad_mag = torch.linalg.norm(grad_tensor, dim=-1).mean(dim=0)
        img_mag = image.mean(dim=0)

        # 2. Mixed Probability Sampling
        grad_prob = grad_mag / (grad_mag.sum() + 1e-8)
        img_prob = img_mag / (img_mag.sum() + 1e-8)

        alpha_grad = 0.7
        prob = alpha_grad * grad_prob + (1.0 - alpha_grad) * img_prob
        prob_flat = prob.flatten()
        prob_flat += 1e-6 / prob_flat.numel()
        prob_flat /= prob_flat.sum()
        if region is not None:                                                  # ADDED: seeds inside the region only
            prob_flat = prob_flat * region.to(device).flatten().to(prob_flat.dtype)
            prob_flat /= prob_flat.sum()
        if seed_prob is not None:                                               # ADDED
            prob_flat = seed_prob.to(prob_flat)

        sampled_indices = torch.multinomial(prob_flat, num_samples=self.num_gaussians, replacement=False)

        unraveled = torch.unravel_index(sampled_indices, spatial_shape)
        sampled_coords = torch.stack(unraveled, dim=-1).float() @ A.T + t          # voxel index -> world mm

        sampled_intensities = image.reshape(image.shape[0], -1)[:, sampled_indices].T

        grad_tensor_mean = grad_tensor.mean(dim=0)
        sampled_grads = grad_tensor_mean.reshape(-1, D_spat)[sampled_indices]

        sampled_grad_mag = torch.linalg.norm(sampled_grads, dim=-1, keepdim=True)
        directions = sampled_grads / (sampled_grad_mag + 1e-8)

        max_grad = grad_mag.max() + 1e-8
        norm_mag = (sampled_grad_mag / max_grad).clamp(0.0, 1.0)

        # 3. K-Nearest Neighbors for Adaptive Base Scaling
        mus_np = sampled_coords.cpu().numpy().astype(np.float32)
        cpu_index = faiss.IndexFlatL2(D_spat)

        try:
            res = faiss.StandardGpuResources()
            index = faiss.index_cpu_to_gpu(res, 0, cpu_index)
        except AttributeError:
            index = cpu_index

        index.add(mus_np)
        D_knn, _ = index.search(mus_np, 4)
        mean_sq_dist = torch.tensor(D_knn[:, 1:]).mean(dim=1, dtype=torch.float32).to(device)
        base_scale = torch.sqrt(mean_sq_dist).clamp(min=self.min_spatial_scale, max=self.max_spatial_scale)
        base_scale = base_scale.unsqueeze(-1)  # (N, 1)

        # 4. Adaptive Anisotropy based on Structure
        scale_along_grad = base_scale * (1.0 - 0.8 * norm_mag)
        scale_ortho = base_scale * (1.0 + 0.5 * norm_mag)

        scale_along_grad = torch.clamp(scale_along_grad, min=self.min_spatial_scale, max=self.max_spatial_scale)
        scale_ortho = torch.clamp(scale_ortho, min=self.min_spatial_scale, max=self.max_spatial_scale)

        prec_along = 1.0 / (scale_along_grad ** 2)
        prec_ortho = 1.0 / (scale_ortho ** 2)

        I = torch.eye(D_spat, device=device).unsqueeze(0)
        d_outer = torch.bmm(directions.unsqueeze(2), directions.unsqueeze(1))

        P_target = prec_along.unsqueeze(-1) * d_outer + prec_ortho.unsqueeze(-1) * (I - d_outer)
        P_target = P_target + I * 1e-6
        L_target = torch.linalg.cholesky(P_target)

        diag_elements_target = torch.diagonal(L_target, dim1=-2, dim2=-1)
        tril_indices = torch.tril_indices(row=D_spat, col=D_spat, offset=-1)

        max_prec_diag = 1.0 / self.min_spatial_scale
        min_prec_diag = 1.0 / self.max_spatial_scale
        eps = 1e-6

        with torch.no_grad():
            self.mus.data = sampled_coords
            self.raw_intensities.data = torch.log(torch.expm1(sampled_intensities.clamp(min=1e-6)))

            diag_clamped = torch.clamp(diag_elements_target, min_prec_diag + eps, max_prec_diag - eps)
            sigmoid_val = (diag_clamped - min_prec_diag) / (max_prec_diag - min_prec_diag)
            self.L_diag.data = torch.logit(sigmoid_val)

            offdiag_target = L_target[:, tril_indices[0], tril_indices[1]]
            offdiag_normalized = offdiag_target / max_prec_diag
            offdiag_clamped = torch.clamp(offdiag_normalized, -1.0 + eps, 1.0 - eps)
            self.L_offdiag.data = torch.atanh(offdiag_clamped)

        print(f"Initialized {self.num_gaussians} Gaussians successfully in {time.time() - start:.2f}s.")
