"""
Weights & Biases logging for the cardiac FRG runs.

Wrapped rather than called directly for two reasons: the training loop stays
readable, and `--no-wandb` degrades to plain stdout instead of crashing on a
machine without credentials.

What gets logged, and why each one earns its place:

  train/l_fm            the objective
  train/grad_norm       pre-clip. The flow matching loss carries a 1/(1-t)^2
                        factor, so a t near the cap produces a genuinely huge
                        gradient. Watching this is how you tell "the clip is
                        doing its job" from "the run is diverging".
  train/steps_per_sec   the run that had to be killed was killed because nobody
                        could see this.
  val/l_fm              12 training subjects means overfitting is the default
                        outcome, not a risk. Measuring it periodically is the
                        whole point of holding two subjects out.
  eval/*                sampled-set metrics, at the end.
  media/primitives      generated vs target positions, projected. The numbers
                        are weak proxies; a picture of where the primitives
                        landed is not.
"""

from __future__ import annotations

from pathlib import Path

from cardiac_eval.wandb_log import PROJECT, WandbRun, flatten_config  # noqa: F401  (the repository's shared W&B logging)

BASELINE = 'generative_prior'
"""The W&B name of the prior's runs (job type, first tag, group prefix), as 'metalearn' is of the meta-learned INR:
project GaussPriors; group = the experiment generative_prior/<target dataset>/<run folder> (the target dataset
takes the place of the INR baselines' compr_<c>); training runs are tagged 'train', evaluations of a checkpoint
(scripts/eval/heldout_world.py) 'eval' and log into the same group."""


def experiment(dataset, out) -> str:
    """The W&B group of a run: generative_prior/<target dataset folder>/<run folder>."""
    return f"{BASELINE}/{Path(str(dataset)).name if dataset else 'lmdb'}/{Path(out).name}"


class RunLogger(WandbRun):
    """The run logger of the cardiac FRG runs: the repository's shared W&B run (cardiac_eval.wandb_log.WandbRun,
    the logging the INR baselines use too) with this script's constructor; with logging off (or no wandb / no API
    key) it prints the metrics instead. With a run_id, every launch of a training run logs into the same wandb run;
    a resumed run re-logs steps wandb already has, so the trainer sets clamp_past around --eval-at-start (a step
    below wandb's counter is then logged at wandb's next accepted step, eval/model_step recording the real one)."""

    def __init__(self, enabled: bool = True, project: str = PROJECT,
                 name: str | None = None, config: dict | None = None,
                 group: str | None = None, tags: list[str] | None = None,
                 run_id: str | None = None, job_type: str | None = BASELINE, mode: str = 'online',
                 entity: str | None = None, dir=None, step_metric: str | None = None):
        super().__init__(project=project, name=name, config=config, group=group, job_type=job_type, tags=tags or [],
                         run_id=run_id, mode=mode if enabled else 'disabled', entity=entity, dir=dir,
                         step_metric=step_metric, print_disabled=True)
        if self.run is not None:
            print(f'  wandb: {self.run.url}')

    def log(self, metrics: dict, step: int | None = None, echo: bool = False,
            commit: bool | None = None):
        super().log(metrics, step=step, commit=commit, echo=echo)
