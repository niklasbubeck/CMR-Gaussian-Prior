"""feat_grid_cohort helpers of train.py and finetune_single.py: the defaults (output root, precisions, compilation), the
runtime arguments, the optimisation step on a batch of subjects' grids and the renderer. The model is models.py; what
all pipelines share (data, runtime, run files, metrics, evaluation, videos, W&B) is the repository's shared/ package."""
import torch
import torch.nn.functional as F

from implicit_baselines.shared import psf, render, run, runtime

BASELINE = "feat_grid_cohort"
DEFAULT_OUT_ROOT = run.results_root() / BASELINE
PRECISIONS = ("auto", "bf16", "fp32")                     # auto: bf16 for the ReLU MLP (the grid lookup is float32)


def add_runtime_args(ap, inherit: bool = False) -> None:
    runtime.add_runtime_args(ap, PRECISIONS, inherit, compile_default="auto",
                             compile_help="torch.compile the decoder (grid lookup + MLP; needs triton; auto: when "
                                          "available).")


def optimisation_step(fwd, decoder, grids, batch, opts, scaler, scheds, loss: str, grid_reg: float, amp_dtype,
                      device: torch.device, psf_k: int = 1, clip_grad: float = 0.0) -> torch.Tensor:
    """One step on a batch (subject indices (B,), coordinates (B, P * psf_k, 4), intensities (B, P)): the batch's grids
    (nn.Embedding rows, sparse gradients), the shared decoder fwd(rows, x) at every PSF sample, averaged per voxel
    (shared.psf.observe); loss = reconstruction + grid_reg x mean f^2 over the batch's grids. opts: the decoder's Adam
    followed by the grids' SparseAdam. Returns the detached (loss, mse, feature RMS, decoder gradient norm) without
    synchronising."""
    subj, x, y = batch
    rows = grids(subj)                                    # (B, P)
    with runtime.autocast(device, amp_dtype):
        pred = fwd(rows, x)
    pred = psf.observe(pred.float(), psf_k)
    rec = F.l1_loss(pred, y) if loss == "l1" else F.mse_loss(pred, y)
    total = rec + grid_reg * rows.square().mean() if grid_reg > 0 else rec
    for o in opts:
        o.zero_grad(set_to_none=True)
    scaler.scale(total).backward()
    scaler.unscale_(opts[0])                              # the norm is logged either way; clipped with clip_grad > 0
    grad_norm = torch.nn.utils.clip_grad_norm_(decoder.parameters(), clip_grad if clip_grad > 0 else float("inf"))
    for o in opts:
        scaler.step(o)
    scaler.update()
    for s in scheds:
        s.step()
    with torch.no_grad():
        mse = rec.detach() if loss == "mse" else F.mse_loss(pred, y)
        return torch.stack([rec.detach(), mse, rows.detach().square().mean().sqrt(), grad_norm.float()])


def renderer(decoder, rows_of, sax, **kw):
    """render(plane, frames) of the decoder, rows_of(si) -> (1, P) the grid of SaxSet subject si; kw: psf, norm,
    device, amp_dtype, chunk (shared.render.renderer). The caller sets the decoder's eval / train mode."""
    return render.renderer(lambda si: (lambda x, r=rows_of(si): decoder(r, x[None])[0]), sax, **kw)
