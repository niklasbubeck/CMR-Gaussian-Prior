"""
Weights & Biases logging of the training scripts, on the repository's shared W&B run (cardiac_eval/wandb_log.py:
WandbRun, the metric / media naming conventions shared with gaussgen). --wandb online needs `wandb login` (or WANDB_API_KEY) once; offline
keeps the run in <run>/wandb/ (upload later with `wandb sync <run>/wandb/offline-run-*`); disabled turns logging off.

All baselines log to one project, PROJECT (--wandb-project); every W&B run has
  group     the experiment: <baseline>/<compr_c>/<run folder> (--wandb-group overrides it). A per-subject baseline's
            subjects form one group -- in the W&B UI a collapsible row, its charts the mean with a shaded range (set
            the range to the std in the chart / workspace "Grouping" options); a multi-subject run is its own group
  job_type  the baseline's W&B name: INR_single_subject (the SIREN of single_subject/; cardiac_eval.wandb_log
            BASELINE_NAMES), metalearn, feat_grid_cohort (filter / group by it)
  name      <compr_c>/<run folder> (per-subject baselines: <compr_c>/<run folder>/<subject>, and one
            <compr_c>/<run folder>/cohort run with the FID / KID pooled over the subjects, shared/per_subject.py)
  tags      the baseline, what the run does (fit / train / meta-train), compr_<c>, the run folder (the split for
            per-subject runs, "images" for subjects that log stills / videos) + --wandb-tags
  config    {"baseline": ..., "experiment": <group>, "run_dir": ..., "compression": compr_<c>, every option of the run}
Panels: train/*, val/*, eval/*, volume/* and video/* against the epoch (multi-subject pipelines; train/* as per-epoch
mean / std over the steps) or the step (single_subject), see WandbLogger's step_metric. A fine-tuning run of a
multi-subject baseline (shared/evaluation.py finetune_wandb) is one more W&B run in its training run's group, job tag
finetune: eval/* (mean over its subjects, eval/<metric>_std the std) and every subject's stills / videos against the
training epoch of the checkpoint, at the last fitting step.
"""
from pathlib import Path

from cardiac_eval.wandb_log import (PROJECT, WandbRun, add_wandb_args, api_key_available,  # noqa: F401
                                    experiment_name, wandb_baseline)


class WandbLogger(WandbRun):
    """The W&B run of a baseline's run (module docstring): cardiac_eval.wandb_log.WandbRun with this package's
    naming. Every method is a no-op when logging is off; a resumed run (run_id from last.pt) continues the same W&B
    run; training never stops for W&B (no API key, a failing wandb.init: a warning, logging off). step_metric: the x
    axis of every panel ("epoch" or "step", logged with every call). baseline: the baseline (its W&B name,
    cardiac_eval.wandb_log.wandb_baseline -- single_subject: INR_single_subject -- is the job type and first tag);
    job_type: what the run does (a tag: fit / train / meta-train / finetune / cohort); name (default <compr_c>/<run
    folder>), tags (more automatic tags); wandb_dir: where wandb writes its files (default run_dir)."""

    def __init__(self, args, run_dir: Path, config: dict, run_id: str | None = None, step_metric: str = "epoch", *,
                 baseline: str, job_type: str, name: str | None = None, tags: tuple = (), wandb_dir: Path | None = None,
                 mode: str | None = None):
        run_dir = Path(run_dir)
        compr = run_dir.parent.name
        baseline = wandb_baseline(baseline)
        experiment = experiment_name(baseline, run_dir)
        super().__init__(project=args.wandb_project, entity=args.wandb_entity, group=args.wandb_group or experiment,
                         job_type=baseline, name=name or f"{compr}/{run_dir.name}",
                         tags=[baseline, job_type, compr, run_dir.name, *tags,
                               *(t for t in args.wandb_tags.split(",") if t)],
                         run_id=run_id, mode=mode or args.wandb, dir=wandb_dir or run_dir, step_metric=step_metric,
                         config={**config, "baseline": baseline, "experiment": experiment, "run_dir": str(run_dir),
                                 "compression": compr})
