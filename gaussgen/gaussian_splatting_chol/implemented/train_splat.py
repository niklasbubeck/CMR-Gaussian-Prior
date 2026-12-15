"""
The slice-splatting trainer: the same Cholesky Gaussian field (field.py), initialisation, PSF, learning-rate schedule,
penalties and CUDA-graph step as train.py, but each step is built from whole SAX slices instead of voxels drawn at
random from the stack, and the field is evaluated by splatting every Gaussian onto those slices instead of summing
each voxel's K nearest Gaussians.

One step (SplatConfig):
  1. pick `slices_per_step` (n; 0 = all) of the fitted SAX slices (held-out ones never), at random without replacement,
     weighted by their number of fitted pixels (`slice_weighting`, Gumbel top-k: no synchronisation), then
     batch_voxels // n pixels uniformly inside each picked slice's sampling region;
  2. splat: every Gaussian (mean mu, precision P' = (Sigma + C)^-1 and amplitude as seen through the slice profile,
     field.observed()) projected onto each picked plane x = o_k + B w (B: the two pixel axes in world mm, w: pixel
     coordinates) is the 2D Gaussian peak * exp(-1/2 (w - w0)^T A (w - w0)) with
        A = B^T P' B (the same for every SAX slice: computed once per step),
        g = B^T P' (o_k - mu),  w0 = -A^-1 g,  peak = amp * exp(-1/2 [(o_k - mu)^T P' (o_k - mu) + g . w0])
     -- exactly the 3D Gaussian through the PSF evaluated on the plane (the footprints of ellipses.py);
  3. each picked pixel is the sum over ALL Gaussians' footprints on its slice (or each slice's `splat_topk`
     strongest): additive  sum_g weight_g c_g,  partition of unity  sum_g weight_g c_g / (sum_g weight_g + 1e-6).
     No K-nearest truncation, no neighbour index, no (batch, K, 3, 3) gathers or scattered gradients: dense
     broadcasting and sums, compiled and captured as one CUDA graph like train.py's step.
The footprint maths (steps 2-3) is plane_splat.py, which the evaluation renderer (render.py, method 'splat', the
default of fit.py) shares: every evaluation plane -- SAX slices, planes between them, long-axis views -- is splatted
with all Gaussians through its own slice profile, the forward model of training. The final PSNR here is the exact
dense splat over every fitted pixel. Single-channel stacks only (SAX).
"""
from __future__ import annotations

import contextlib
import math
import time
from dataclasses import dataclass, replace
from pathlib import Path

import torch
import torch.nn.functional as F

from .field import SAXGaussianIntensityField
from .plane_splat import footprint_sum, plane_footprints

# one compiled splat per slice count (static shapes): a cohort loop meets ~5-10 of them; dynamo's default limit (8)
# would silently fall back to eager after that
for _name in ("recompile_limit", "cache_size_limit"):
    if hasattr(torch._dynamo.config, _name):
        setattr(torch._dynamo.config, _name, max(64, getattr(torch._dynamo.config, _name)))
from .train import (RegionDistance, TrainConfig, initialise, psf_covariance_world, region_margin,
                    relative_lr_factor, sym3_extreme_eigs, use_compile)


@dataclass
class SplatConfig(TrainConfig):
    slices_per_step: int = 0                 # n: SAX slices per step; 0 = every fitted slice (best: 1024 Gaussians,
    #                                          4096 px: n = 1 / 2 / 4 / 8 / all 29.9 / 30.7 / 30.9 / 31.2 / 31.2 dB PoU)
    slice_weighting: str = 'pixels'          # pick slices with probability ~ fitted pixels ('pixels') or 'uniform'
    splat_topk: int | None = None            # per picked slice, only its k strongest Gaussians (peak); None = all
    batch_voxels: int | None = 8192          # pixels per step (N), batch_voxels // n per picked slice; 8192 x 3000
    #                                          steps: the 2026-11-13 sweep's pick (+0.4-0.5 dB over 4096 for ~1 s)
    K: int = 256                             # additive-initialisation neighbours (training, evaluation: all)
    knn_update_rate: int = 50                # here: how often the region penalty's nearest voxels are refreshed


def splat(field: SAXGaussianIntensityField, B: torch.Tensor, origins: torch.Tensor, w: torch.Tensor,
          topk: int | None = None) -> torch.Tensor:
    """The field at pixels w (n, m, 2) (pixel coordinates) of n planes x = origins[k] + B w (origins (n, 3), B (3, 2)
    world mm per pixel), through the PSF of field.observed(): (n, m), every Gaussian (or each plane's topk strongest)
    splatted onto its plane (module docstring; the footprint maths, shared with the evaluation: plane_splat.py)."""
    with torch.autocast(w.device.type, enabled=False):
        P2, amp = field.observed()                                                 # (G, 3, 3), (G,) or None
        P2 = P2.float()
        mu, c = field.mus.float(), field.intensities.float()[:, 0]
        w0, peak, a, b, d = plane_footprints(P2, mu, B, origins, amp.float() if amp is not None else None)
        if topk is not None and topk < mu.shape[0]:
            idx = peak.topk(topk, dim=1).indices                                    # (n, k)
            peak, w0 = peak.gather(1, idx), w0.gather(1, idx[..., None].expand(-1, -1, 2))
            a, b, d, c = a[idx], b[idx], d[idx], c[idx]                             # (n, k)
        else:
            a, b, d, c = a[None], b[None], d[None], c[None]                         # (1, G)
        return footprint_sum(w, w0, peak, a, b, d, c, field.additive)


def fit_stack(subject_out_dir: Path, img_tensor: torch.Tensor, affine, cfg: SplatConfig, device: torch.device,
              log_plots: bool = False, log_images: bool = False, region: torch.Tensor | None = None,
              on_eval=None, eval_steps=()) -> dict:
    """train.fit_stack's interface (img_tensor (1, X, Y, S) in [0, 1], affine voxel -> world mm, region (X, Y, S):
    the fitted voxels), trained by slice splatting. Returns dict(gs, gs_raw, coords, knn_cache=None, knn_index=None,
    final_psnr, fit_seconds, history, cfg)."""
    if not isinstance(cfg, SplatConfig):
        cfg = SplatConfig(**{k: v for k, v in cfg.__dict__.items()})
    if img_tensor.shape[0] != 1:
        raise ValueError("train_splat: single-channel stacks only")
    affine = torch.as_tensor(affine, dtype=torch.float32, device=device)
    A3, t_aff = affine[:3, :3], affine[:3, 3]
    _, X, Y, S = img_tensor.shape
    keep = (region.to(device).bool() if region is not None
            else torch.ones(X, Y, S, dtype=torch.bool, device=device))
    ijk = keep.nonzero()
    coords = ijk.float() @ A3.T + t_aff                                             # fitted voxels, world mm
    vals = img_tensor[0][keep].float()
    num_voxels = coords.shape[0]

    psf = psf_covariance_world(affine.cpu().numpy(), cfg).to(device) if cfg.use_psf else None
    gs = SAXGaussianIntensityField(num_gaussians=cfg.num_gaussians, in_dim=3, out_dim=1,
                                   coord_bounds=(coords.min(0).values.cpu(), coords.max(0).values.cpu()),
                                   min_spatial_scale=cfg.min_spatial_scale, max_spatial_scale=cfg.max_spatial_scale,
                                   use_psf=cfg.use_psf, psf_cov=psf, additive=cfg.additive).to(device)
    t_init = time.time()
    initialise(gs, cfg, img_tensor, affine, region)              # image-based (by the render mode) or random
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize()
    init_seconds = time.time() - t_init                          # counted in the fit time; the data preparation below
                                                                 # is not (as the INR baselines' clocks)

    # the fitted slices as padded pixel tables (static shapes for the CUDA graph)
    slices = [k for k in range(S) if bool(keep[..., k].any())]
    S_fit = len(slices)
    counts = torch.tensor([int(keep[..., k].sum()) for k in slices], device=device)
    maxP = int(counts.max())
    pix = torch.zeros(S_fit, maxP, 2, device=device)
    tgt = torch.zeros(S_fit, maxP, device=device)
    for r, k in enumerate(slices):
        ij = keep[..., k].nonzero().float()
        pix[r, :len(ij)] = ij
        tgt[r, :len(ij)] = img_tensor[0, ..., k][keep[..., k]].float()
    origins = torch.stack([A3[:, 2] * k + t_aff for k in slices])                   # (S_fit, 3)
    B = A3[:, :2].contiguous()                                                      # (3, 2) world mm per pixel
    n = S_fit if int(cfg.slices_per_step) <= 0 else max(1, min(int(cfg.slices_per_step), S_fit))
    batch = int(cfg.batch_voxels) if cfg.batch_voxels else int(num_voxels * cfg.sample_prop)
    m = max(1, batch // n)
    log_w = (counts.float().log() if cfg.slice_weighting == 'pixels' else torch.zeros(S_fit, device=device))
    print(f"Slice splatting: {n} of {S_fit} slices x {m} pixels per step ({n * m} pixels), "
          f"{'all' if not cfg.splat_topk else cfg.splat_topk} Gaussians per slice, slices by {cfg.slice_weighting}")

    compiled = use_compile(cfg)
    gs.compile_psf = compiled and cfg.compile_psf
    splat_fn = torch.compile(splat, dynamic=False) if compiled else splat          # static shapes (graph)
    graph_mode = str(cfg.cuda_graph).lower()
    use_graph = torch.device(device).type == 'cuda' and (graph_mode in ('on', 'true', '1')
                                                         or (graph_mode == 'auto' and not cfg.amp))
    if use_graph and cfg.amp:
        raise ValueError("cuda_graph='on' needs amp off")
    method = cfg.aniso_method if cfg.aniso_method != 'auto' else ('closed' if compiled or use_graph else 'eigh')
    log_max_aniso = math.log(cfg.max_aniso)

    def aniso_penalty(P):
        P = P.float()
        if method == 'eigh':
            lam = torch.linalg.eigvalsh(P).clamp_min(1e-12)
            lo, hi = lam[:, 0], lam[:, -1]
        else:
            lo, hi = sym3_extreme_eigs(P)
        return F.relu(0.5 * (hi.log() - lo.log()) - log_max_aniso).pow(2).mean()
    if compiled and method == 'closed':
        aniso_penalty = torch.compile(aniso_penalty)

    t0 = time.time() - init_seconds                              # the fit clock: initialisation + optimisation
    region_dist = RegionDistance(coords)
    margin = region_margin(cfg, affine)
    field_mus = gs.mus

    def lr0(v):
        v = cfg.lr_scale * v
        return torch.tensor(v, dtype=torch.float32, device=device) if use_graph else v
    optimizer = torch.optim.Adam([
        {'params': [gs.mus], 'lr': lr0(cfg.lr_mus), 'name': 'mus'},
        {'params': [gs.raw_intensities], 'lr': lr0(cfg.lr_intensities), 'name': 'intensities'},
        {'params': [gs.L_diag], 'lr': lr0(cfg.lr_L_diag), 'name': 'L_diag'},
        {'params': [gs.L_offdiag], 'lr': lr0(cfg.lr_L_offdiag), 'name': 'L_offdiag'}],
        fused=torch.device(device).type == 'cuda', capturable=use_graph)
    if cfg.lr_final_factor is not None or cfg.warmup_steps > 0:
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: relative_lr_factor(s, cfg))
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.max_epochs,
                                                               eta_min=cfg.scheduler_eta_min)
    scaler = torch.amp.GradScaler('cuda', enabled=cfg.amp)

    def predict_all(field) -> torch.Tensor:
        """The exact dense splat at every fitted pixel (all Gaussians), in the order of `coords` / `vals`."""
        vol = torch.zeros(X, Y, S, device=device)
        with torch.no_grad():
            for r, k in enumerate(slices):
                cnt = int(counts[r])
                for i in range(0, cnt, 8192):
                    j = min(i + 8192, cnt)
                    p = pix[r, i:j].long()
                    vol[p[:, 0], p[:, 1], k] = splat(field, B, origins[r:r + 1], pix[r:r + 1, i:j])[0]
        return vol[keep]

    def full_psnr(field) -> float:
        mse = float(((predict_all(field) - vals) ** 2).mean())
        return 10 * math.log10(1.0 / mse) if mse > 0 else 100.0

    loss_hist = torch.zeros(cfg.max_epochs, device=device)

    def step_body():
        if n < S_fit:                                                # weighted pick without replacement (Gumbel)
            keys = log_w - torch.log(-torch.log(torch.rand(S_fit, device=device).clamp_min(1e-12)))
            sel = keys.topk(n).indices
        else:
            sel = torch.arange(S_fit, device=device)
        cnt = counts[sel]
        idx = torch.minimum((torch.rand(n, m, device=device) * cnt[:, None].float()).long(), cnt[:, None] - 1)
        w = pix[sel[:, None], idx]                                                  # (n, m, 2)
        y = tgt[sel[:, None], idx]                                                  # (n, m)
        pred = splat_fn(gs, B, origins[sel], w, cfg.splat_topk)
        loss = F.mse_loss(pred, y)
        total = loss
        if cfg.region_reg > 0:
            total = total + cfg.region_reg * F.relu(region_dist(field_mus, cached=True) - margin).pow(2).mean()
        if cfg.aniso_reg > 0:
            P_step = getattr(gs, 'last_precision', None)
            total = total + cfg.aniso_reg * aniso_penalty(P_step if P_step is not None
                                                          else gs.get_precision_matrices())
        return loss, total

    history = {'epoch': [], 'loss': [], 'psnr_epoch': [], 'psnr': []}
    track_seconds = 0.0
    eval_steps = set(int(s) for s in eval_steps)

    def evaluate_at(step):
        nonlocal track_seconds
        torch.cuda.synchronize(); te = time.time()
        gs.eval()
        on_eval(step, gs, te - t0 - track_seconds)
        gs.train()
        torch.cuda.synchronize(); track_seconds += time.time() - te

    if on_eval is not None and 0 in eval_steps:
        evaluate_at(0)

    graph, graph_loss, GRAPH_WARMUP = None, None, 3
    side = torch.cuda.Stream() if use_graph else None
    print(f"Training step: {'one CUDA graph (after %d eager warm-up steps)' % GRAPH_WARMUP if use_graph else 'eager'}"
          f"{', compiled' if compiled else ''}; anisotropy eigenvalues: {method}")
    loss = torch.zeros((), device=device)
    for epoch in range(cfg.max_epochs):
        if cfg.region_reg > 0 and epoch % cfg.knn_update_rate == 0:
            region_dist.refresh(field_mus)
        if use_graph and epoch >= GRAPH_WARMUP:
            if graph is None:
                torch.cuda.synchronize()
                optimizer.zero_grad(set_to_none=True)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    graph_loss, graph_total = step_body()
                    graph_total.backward()
                    optimizer.step()
            graph.replay()
            loss = graph_loss
        else:
            if use_graph:
                side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side) if use_graph else contextlib.nullcontext():
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast('cuda', enabled=cfg.amp):
                    loss, total = step_body()
                scaler.scale(total).backward()
                scaler.step(optimizer)
                scaler.update()
            if use_graph:
                torch.cuda.current_stream().wait_stream(side)
        scheduler.step()
        history['epoch'].append(epoch); loss_hist[epoch] = loss.detach().reshape(())
        if cfg.print_every and epoch % cfg.print_every == 0:
            print(f"Epoch {epoch:03d} | Time: {time.time() - t0:.2f}s | Loss: {loss.item():.4f}")
        if cfg.track_every and (epoch % cfg.track_every == 0 or epoch == cfg.max_epochs - 1):
            torch.cuda.synchronize(); tt = time.time()
            history['psnr_epoch'].append(epoch); history['psnr'].append(full_psnr(gs))
            torch.cuda.synchronize(); track_seconds += time.time() - tt
        if on_eval is not None and epoch + 1 in eval_steps:
            evaluate_at(epoch + 1)

    torch.cuda.synchronize()
    fit_seconds = time.time() - t0 - track_seconds
    print(f"Training complete in {time.time() - t0:.2f}s.")
    final_psnr = full_psnr(gs)
    print(f"--> Final Full Volume PSNR: {final_psnr:.2f} dB")
    with torch.no_grad():
        dist = region_dist(field_mus)
        lam = torch.linalg.eigvalsh(gs.get_precision_matrices().float()).clamp_min(1e-12)
        ratio = (lam[:, -1] / lam[:, 0]).sqrt()
    history['outside'] = int((dist > margin).sum())
    history['dist_p95'], history['dist_max'] = float(dist.quantile(0.95)), float(dist.max())
    history['outside_far'] = int((dist > 3 * margin).sum())
    history['aniso_median'], history['aniso_p95'] = float(ratio.median()), float(ratio.quantile(0.95))
    print(f"--> Gaussians beyond the region margin ({margin:.1f} mm): {history['outside']} of {cfg.num_gaussians}")
    print(f"--> Region distance of the means (mm): p95 {history['dist_p95']:.1f}, max {history['dist_max']:.1f}; "
          f"beyond 3 x margin: {history['outside_far']}")
    print(f"--> Gaussian shape: sigma_max / sigma_min median {history['aniso_median']:.2f}, p95 "
          f"{history['aniso_p95']:.2f}")
    history['loss'] = loss_hist.tolist()
    return dict(gs=gs, gs_raw=gs, coords=coords, knn_cache=None, knn_index=None, final_psnr=final_psnr,
                fit_seconds=fit_seconds, history=history, cfg=cfg)
