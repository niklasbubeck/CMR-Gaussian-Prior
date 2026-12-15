"""
Fit a coordinate MLP f(x, y, z, t) -> intensity (models.py; default the SIREN of the locked-in recipe,
shared/recipe.py) to the cine CMR of each subject of a cohort -- the classic per-scene INR, one network per subject,
trained from a random initialisation, one subject after another -- save checkpoints along training and summarise the
metrics over the cohort: mean, std, min, median and max per metric and step. The baseline the multi-subject pipelines
are measured against: what one network learns of one subject with no prior from other subjects, over the same
validation / test subjects their fine-tuning scripts fit.

The network sees the same fixed physical coordinates as the multi-subject pipelines (shared/coords.py: x, y / sampling
radius, z / 100 mm, t = frame / T), so step 0 is exactly a metalearn epoch-0 network with the same --model-seed. The
recipe: SIREN omega 30, depth 5, width from --param-fraction / --params (shared/sizing.py), Adam with a 0.5 % warm-up
and a cosine decay from 1e-3 to 1e-5 (schedule A, 2026-11-12), 10k steps of 8192 voxels x 16 PSF samples (5k x 4096 before 2026-11-19).

The loop -- cohort selection (--split, --start-index, --n-subjects, --subjects, --shard), data, PSF forward model,
checkpoints, evaluation (shared.evaluation metrics, whole-volume PSNR, stills / videos, NIfTI), cohort statistics
(cohort_summary.csv, metrics.csv), W&B and --resume -- is shared/per_subject.py (its docstring has the details).

Output (<out-root>/compr_<c>/<run-name>/): config.json, subjects.json, the cohort statistics, <subject>/ (logs,
checkpoints, videos, predictions), DONE.

Usage: python single_subject/train.py [--split val|test|train] [--start-index I] [--n-subjects N | --subjects ID ...]
         [--data-dir DIR] [--out-root DIR] [--run-name NAME] [--resume] [--steps 5000] [--param-fraction 0.1]
         [--depth 5] [--width 256] [--activation sine] [--holdout every2] [--psf-samples 16] [--wandb online] ...
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))       # repository root: implicit_baselines.shared
from implicit_baselines.shared import optim, per_subject, recipe, sizing  # noqa: E402

import models  # noqa: E402


class SirenSpec(per_subject.Spec):
    """The coordinate MLP of models.py with the recipe's optimiser (shared/recipe.py)."""
    baseline = "single_subject"
    doc = __doc__

    def add_model_args(self, ap) -> None:
        models.add_model_args(ap)

    def add_optimisation_args(self, g) -> None:
        g.add_argument("--lr", type=float, default=None,
                       help="Peak learning rate of Adam (with --optimizer muon: of the non-hidden parameters), decayed "
                            "to --lr-min-factor x lr. Default: the recipe's 1e-3 (shared/recipe.py; lower it for long "
                            "runs of wide networks, which collapsed at 1e-3)")
        optim.add_optimizer_args(g)

    def plan_size(self, args, ids, slices_from_cohort):
        return sizing.plan(args, ids, models.Encoding(models.model_config(args)).out_dim,
                           slices_from_cohort=slices_from_cohort)

    def resolve_defaults(self, args, size) -> None:
        if args.lr is None:                               # the recipe's learning rate for this compression
            args.lr = recipe.lr_for(recipe.compression(size))
            warning = recipe.long_run_warning(args.lr, recipe.compression(size), args.steps)
            if warning:
                print(warning, flush=True)
        super().resolve_defaults(args, size)

    def model_config(self, args, size):
        return models.model_config(args)

    def build_model(self, cfg, device):
        return models.INR(cfg).to(device)

    def config_from_dict(self, d):
        return models.ModelConfig(**d)

    def describe_model(self, model) -> str:
        return models.describe(model)

    def build_optimizers(self, model, args, device) -> list:
        hidden = [model.params[f"w{l}"] for l in range(1, model.n_layers - 1)]    # hidden -> hidden weight matrices
        return optim.build(optim.config(args), hidden, model.parameters(), args.lr, device)

    def describe_optimizers(self, opts, args) -> str:
        return optim.describe(optim.config(args), opts, args.lr)

    def learning_rates(self, opts, args) -> dict:
        return optim.learning_rates(opts, optim.config(args))


def main():
    per_subject.main(SirenSpec())


if __name__ == "__main__":
    main()
