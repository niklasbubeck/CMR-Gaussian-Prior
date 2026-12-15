"""
feat_grid_cohort inference with the single-subject loop (shared/per_subject.py): every unseen subject gets its own grid --
the mean training grid of the checkpoint by default, or random N(0, the training run's --grid-init-std^2) / zeros
(--grid-start) -- optimised through the FROZEN shared decoder of a train.py checkpoint (--decoder-checkpoint
checkpoints/step_<s>.pt) with exactly the single-subject budget and loop of every other method: 10k steps x 8192
region voxels x 16 PSF samples, the same seed and voxel draws, a 50-step warm-up and exponential decay to 1 % of
Adam (--lr, default 0.03: the best 10k-step inference lr of the 2026-11-19 tuning, mean start), evaluations at 0, 1, 2, 4, ..., every --eval-every steps and at the end, fit times, hold-outs, cohort
statistics, --resume / --shard -- plus the training run's L2 prior (--grid-reg). Only the grid is optimised; the
per-subject parameters are exactly the grid (the compression budget), checkpoints hold grid and decoder.

Usage (slurm/finetune_single.sh picks this script for feat_grid_cohort runs):
  python implicit_baselines/feat_grid_cohort/finetune_single.py --data-dir DIR --split val \\
      --decoder-checkpoint <run>/checkpoints/step_0016000.pt [--holdout none] [--out-root DIR --run-name NAME] ...
Output: as single_subject/train.py (<out-root>/compr_<C>/<run-name>/<subject>/...), compr_<C> from the training run.
"""
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))       # repository root: implicit_baselines.shared
sys.path.insert(0, str(Path(__file__).resolve().parent))
from implicit_baselines.shared import files, per_subject  # noqa: E402

import models  # noqa: E402


class GridField(nn.Module):
    """predict(x (N, 4)) -> (N,): the frozen shared decoder on this subject's grid (the only trainable parameter)."""

    def __init__(self, cfg: models.GridConfig, decoder_state: dict | None, start: torch.Tensor | None):
        super().__init__()
        self.decoder = models.GridDecoder(cfg)
        if decoder_state is not None:
            self.decoder.load_state_dict(decoder_state)
        self.decoder.requires_grad_(False)
        self.grid = nn.Parameter(start.clone().float() if start is not None
                                 else torch.randn(cfg.grid_params) * cfg.init_std)

    def train(self, mode: bool = True):
        super().train(mode)
        self.decoder.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.grid[None], x[None])[0]


class GridSpec(per_subject.Spec):
    baseline = "feat_grid_cohort_single"
    doc = __doc__
    size_group = "grid size (from the decoder checkpoint's training run)"
    precisions = ("auto", "bf16", "fp32")

    def __init__(self):
        self._ck = None
        self._start = "random"

    def checkpoint(self, args) -> dict:
        if self._ck is None:
            if not args.decoder_checkpoint:
                raise SystemExit("--decoder-checkpoint is required")
            path = Path(args.decoder_checkpoint)
            ck = files.load_ckpt(path)
            run = path.parent.parent
            self._ck = dict(path=str(path), run=str(run), model_config=ck["model_config"], model=ck["model"],
                            mean_grid=ck["mean_grid"], step=ck["step"], epoch=ck["epoch"],
                            train=json.loads((run / "config.json").read_text()))
        return self._ck

    def add_model_args(self, ap) -> None:
        g = ap.add_argument_group("shared decoder (frozen) and the subject's grid")
        g.add_argument("--decoder-checkpoint", type=Path, default=None, metavar="PT",
                       help="A train.py checkpoint (checkpoints/step_<s>.pt): its decoder")
        g.add_argument("--grid-start", choices=("random", "zeros", "mean"), default="mean",
                       help="The initial grid: N(0, the training run's --grid-init-std^2), zeros, or the mean training "
                            "grid of the checkpoint. Default: %(default)s")
        g.add_argument("--grid-reg", type=float, default=None,
                       help="Weight of the L2 prior mean f^2. Default: the training run's")

    def add_optimisation_args(self, g) -> None:
        g.add_argument("--lr", type=float, default=0.03,
                       help="Peak learning rate of the grid's Adam (0.03: best of 0.3 / 0.03 for 10k-step inference "
                            "on the 2026-11-19 tuned checkpoint). Default: %(default)s")

    def plan_size(self, args, ids, slices_from_cohort) -> dict:
        size = dict(self.checkpoint(args)["train"]["size"])
        if getattr(args, "compr_label", None):
            size["compr_label"] = args.compr_label
        return size

    def describe_size(self, size: dict) -> str:
        cfg = models.GridConfig.from_dict(size["grid"])
        return (f"grid size (the training run's): {models.describe(cfg, size['radius_mm'])}; "
                f"{100 * size['params_over_voxels']:.2f} % of a typical subject")

    def activation(self, args) -> str:
        return self.checkpoint(args)["model_config"]["mlp_activation"]

    def resolve_defaults(self, args, size) -> None:
        self.checkpoint(args)                             # loaded also when resuming (no sizing then)
        self._start = args.grid_start                     # after a resume restored the run's settings
        super().resolve_defaults(args, size)

    def model_config(self, args, size):
        return models.GridConfig.from_dict(self.checkpoint(args)["model_config"])

    def build_model(self, cfg, device) -> torch.nn.Module:
        ck, start = self._ck, None
        if ck and self._start == "zeros":
            start = torch.zeros(cfg.grid_params)
        elif ck and self._start == "mean":
            start = ck["mean_grid"]
        return GridField(cfg, ck["model"] if ck else None, start).to(device)

    def config_from_dict(self, d: dict):
        return models.GridConfig.from_dict(d)

    def describe_model(self, model) -> str:
        r = self._ck["train"]["size"]["radius_mm"]
        return (f"{models.describe(model.decoder.cfg, r)}; decoder frozen, from {self._ck['path']} (step "
                f"{self._ck['step']}, epoch {self._ck['epoch']}); optimised: the grid ({model.grid.numel()} params, "
                f"start {self._start})")

    def build_optimizers(self, model, args, device) -> list:
        return [torch.optim.Adam([model.grid], lr=args.lr)]

    def describe_optimizers(self, opts, args) -> str:
        return f"grid: Adam (lr {args.lr:g}); L2 prior {self.grid_reg(args):g} x mean f^2"

    def grid_reg(self, args) -> float:
        return self.checkpoint(args)["train"]["grid_reg"] if args.grid_reg is None else args.grid_reg

    def regulariser(self, model, args):
        w = self.grid_reg(args)
        return (lambda: w * model.grid.square().mean()) if w > 0 else None


def main():
    per_subject.main(GridSpec())


if __name__ == "__main__":
    main()
