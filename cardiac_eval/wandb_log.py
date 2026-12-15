"""
Weights & Biases logging of every method (implicit_baselines/shared/wandb_utils.py and gaussgen's
generative_prior/cardiac/logging.py build their run wrappers on WandbRun).

WandbRun is a wandb run, or a no-op when logging is off; a run never stops for W&B: mode 'online' without a configured
API key (not logged in), a missing wandb package or a failing wandb.init only warn and turn logging off. A run_id
resumes that W&B run (resume='allow').

Naming conventions (both methods):
  eval/<metric>                the evaluation metrics (cardiac_eval.metrics: psnr*, ssim*, lpips*, fid*, kid*; per
                               subject, or the mean over subjects with eval/<metric>_std)
  image/<subject>, image_la/<subject>, image_interp/<subject>, image_holdout/<subject>
                               the montages of cardiac_eval.images (SAX, long-axis views, planes halfway between
                               slices, held-out slices); video/... for cines (media())
  train/*, val/*, curves/*, pooled/*, cohort/*, media/*
                               training statistics, validation, learning-curve figures, cohort-level metrics, figures

  WandbRun(project=, name=, config=, group=, job_type=, tags=, run_id=, mode=, dir=, entity=, step_metric=)
    .log(metrics, step=None, commit=None, echo=False)   scalars / media; step=None: wandb's own counter (or the
                                                         step_metric logged inside metrics)
    .summary(metrics), .image(...), .video(...), .media(files, prefix, caption), .log_figure / log_video / log_table
    .id, .finish()
  api_key_available(), flatten_config(...), jsonable(...), PROJECT, experiment_name(baseline, run_dir),
  add_wandb_args(group)
"""
from __future__ import annotations

import os
import warnings
from dataclasses import asdict, is_dataclass
from pathlib import Path

import numpy as np

from .files import jsonable  # noqa: F401  (one implementation: files.py)

PROJECT = "GaussPriors"                                   # the W&B project of every method (--wandb-project)


BASELINE_NAMES = {"single_subject": "INR_single_subject"}
"""The W&B names of baselines whose code / results-folder name alone is ambiguous: the per-subject SIREN of
implicit_baselines/single_subject/ is 'INR_single_subject' on W&B (gaussgen's Gaussian
fits are 'GaussPoU_single_subject' / 'GaussAdd_single_subject'). Its folders keep their name."""


def wandb_baseline(baseline: str) -> str:
    """The W&B name (job type, first tag, group prefix) of a baseline (BASELINE_NAMES; else the name itself)."""
    return BASELINE_NAMES.get(baseline, baseline)


def experiment_name(baseline: str, run_dir) -> str:
    """The W&B group of a run: <baseline>/<compr_c>/<run folder>."""
    run_dir = Path(run_dir)
    return f"{baseline}/{run_dir.parent.name}/{run_dir.name}"


def add_wandb_args(g) -> None:
    """--wandb, --wandb-project, --wandb-entity, --wandb-group, --wandb-tags into argparse group g."""
    g.add_argument("--wandb", choices=("online", "offline", "disabled"), default="online", help="Default: %(default)s")
    g.add_argument("--wandb-project", default=PROJECT, help="Default: %(default)s (every method)")
    g.add_argument("--wandb-entity", default=None)
    g.add_argument("--wandb-group", default=None,
                   help="Default: the experiment, <baseline>/<compr_c>/<run folder> (the baseline is the job type)")
    g.add_argument("--wandb-tags", default="", help="Comma-separated, added to the automatic ones")
    g.add_argument("--wandb-subjects", type=int, default=10,
                   help="Per-subject loops (single-subject fits, fine-tunes, Gaussian fits): a W&B run only for the "
                        "first N subjects of the cohort (their curves and stills); the others log locally only, and "
                        "the cohort's pooled run is unaffected. -1: every subject. Default: %(default)s (W&B storage)")


def subject_mode(args, position: int) -> str:
    """The W&B mode of the subject at cohort position `position` (0-based): args.wandb for the first
    --wandb-subjects subjects, else 'disabled'."""
    n = getattr(args, "wandb_subjects", -1)
    return args.wandb if n is None or n < 0 or position < n else "disabled"


MEDIA_PREFIXES = ("video/*", "image/*", "video_la/*", "image_la/*", "video_interp/*", "image_interp/*",
                  "video_holdout/*", "image_holdout/*")
PREFIXES = ("train/*", "val/*", "eval/*", "volume/*", *MEDIA_PREFIXES, "curves/*", "pooled/*", "cohort/*", "media/*")
MEDIA_NOTES = {"": "", "_la": " (long-axis views)", "_interp": " (planes halfway between SAX slices: GT k | "
                                                                "prediction | GT k + 1)",
               "_holdout": " (held-out slices)"}


def api_key_available() -> bool:
    """A W&B API key is configured: WANDB_API_KEY, or an entry in the netrc file `wandb login` writes for the W&B
    server (api.wandb.ai, or the installed wandb's base URL, e.g. api.forge.coreweave.com; WANDB_BASE_URL)."""
    if os.environ.get("WANDB_API_KEY"):
        return True
    hosts = {"api.wandb.ai"}
    try:
        from urllib.parse import urlparse

        import wandb
        hosts.add(urlparse(wandb.Settings().base_url).hostname or "api.wandb.ai")
    except Exception:                                                     # noqa: BLE001
        pass
    for p in (os.environ.get("NETRC"), Path.home() / ".netrc", Path.home() / "_netrc"):
        try:
            if p and Path(p).is_file():
                text = Path(p).read_text(errors="ignore")
                if any(f"machine {h}" in text for h in hosts):
                    return True
        except OSError:
            pass
    return False


def flatten_config(*objs) -> dict:
    """Merge argparse namespaces / dataclasses / dicts into one flat config (non-scalar values as strings)."""
    out = {}
    for o in objs:
        if o is None:
            continue
        if is_dataclass(o):
            d = asdict(o)
        elif hasattr(o, "__dict__"):
            d = dict(vars(o))
        else:
            d = dict(o)
        for k, v in d.items():
            if k.startswith("_"):                         # private, e.g. a resumed EMA state
                continue
            out[k] = v if isinstance(v, (int, float, str, bool, type(None))) else str(v)
    return out


class WandbRun:
    """A wandb run (module docstring) or a no-op. step_metric: the x axis of every panel under PREFIXES (logged
    inside each log call), or None for wandb's own step. print_disabled: print the metrics of log() when logging is
    off (stdout fallback)."""

    #: While True, a log() step below wandb's counter (a resumed run re-logging steps it already has) is logged at
    #: wandb's next accepted step instead, with eval/model_step recording the actual one (wandb drops past steps).
    clamp_past = False
    _floor = 0                                            # first step still free after a committed row

    def __init__(self, *, project: str, name: str | None = None, config: dict | None = None,
                 group: str | None = None, job_type: str | None = None, tags=(), run_id: str | None = None,
                 mode: str = "online", dir: str | Path | None = None, entity: str | None = None,
                 step_metric: str | None = None, print_disabled: bool = False):
        self.run, self._wandb, self.print_disabled = None, None, print_disabled
        if mode == "disabled":
            return
        if mode == "online" and not api_key_available():
            warnings.warn("W&B logging disabled for this run: no API key configured (run `wandb login` once, or set "
                          "WANDB_API_KEY; mode 'offline' logs locally without one)", stacklevel=3)
            return
        try:
            import wandb
            self._wandb = wandb
            self.run = wandb.init(project=project, entity=entity, group=group, job_type=job_type, name=name,
                                  tags=list(dict.fromkeys(str(t)[:64] for t in tags if t)), id=run_id,
                                  resume="allow" if run_id else None, dir=str(dir) if dir else None, mode=mode,
                                  config=jsonable(config or {}))
        except Exception as e:                            # noqa: BLE001 (never stop a run over W&B)
            warnings.warn(f"W&B logging disabled for this run: wandb.init failed ({e})", stacklevel=3)
            self.run = None
            return
        if step_metric:
            for m in ("step", "epoch"):
                self.run.define_metric(m)
            for prefix in PREFIXES:
                self.run.define_metric(prefix, step_metric=step_metric)

    # ------------------------------------------------------------------------------------------------------ state
    @property
    def enabled(self) -> bool:
        return self.run is not None

    @property
    def id(self) -> str | None:
        return self.run.id if self.run is not None else None

    @property
    def url(self) -> str | None:
        return self.run.url if self.run is not None else None

    # ---------------------------------------------------------------------------------------------------- scalars
    def _wstep(self, step):
        if step is None or not self.clamp_past or self.run is None:
            return step, {}
        nxt = max(int(self.run.step), self._floor)
        return (nxt, {"eval/model_step": step}) if step < nxt else (step, {})

    def log(self, metrics: dict, step: int | None = None, commit: bool | None = None, echo: bool = False) -> None:
        if self.run is not None:
            s, extra = self._wstep(step)
            if s is None and commit is None:
                self.run.log({**metrics, **extra})
            else:
                self.run.log({**metrics, **extra}, step=s, commit=commit)
            if commit and s is not None:
                self._floor = s + 1
        if echo or (self.run is None and self.print_disabled):
            body = "  ".join(f"{k} {v:.4g}" if isinstance(v, (int, float)) else f"{k} {v}" for k, v in metrics.items()
                             if not hasattr(v, "_log_type"))
            print(f"  step {step:6d}  {body}" if step is not None else f"  {body}")

    def summary(self, metrics: dict) -> None:
        if self.run is not None:
            self.run.summary.update(metrics)
        elif self.print_disabled:
            for k, v in metrics.items():
                print(f"  {k}: {v}")

    # ------------------------------------------------------------------------------------------------------ media
    def image(self, img, caption: str | None = None):
        """A wandb.Image of a path, an array or a matplotlib figure."""
        return self._wandb.Image(str(img) if isinstance(img, Path) else img, caption=caption)

    def video(self, src, caption: str | None = None, fps: int = 10, format: str | None = None):
        """A wandb.Video of a video file or frames (T, C, H, W) / (T, H, W) uint8."""
        if isinstance(src, (str, Path)):
            return self._wandb.Video(str(src), caption=caption, format=format or Path(src).suffix[1:])
        a = np.asarray(src)
        if a.ndim == 3:
            a = np.repeat(a[:, None], 3, 1)
        return self._wandb.Video(a, caption=caption, fps=fps, format=format or "gif")

    def media(self, files: dict, prefix: str, caption: str) -> dict:
        """W&B entries of montage files ({still, video}[_la, _interp, _holdout]: paths, as written by
        cardiac_eval.images.save) under prefix: image[_la, ...]/<prefix>, video[_la, ...]/<prefix>. Empty when
        logging is off."""
        if self.run is None:
            return {}
        out = {}
        for key, path in files.items():
            kind = "video" if key.startswith("video") else "image"
            suffix = next((s for s in ("_la", "_interp", "_holdout") if key.endswith(s)), "")
            cap = caption + MEDIA_NOTES[suffix]
            out[f"{kind}{suffix}/{prefix}"] = self.video(Path(path), cap) if kind == "video" else \
                self.image(Path(path), cap)
        return out

    def log_figure(self, key: str, fig, step: int | None = None) -> None:
        if self.run is not None:
            self.log({key: self.image(fig)}, step=step)

    def log_video(self, key: str, frames, fps: int = 8, step: int | None = None) -> None:
        """(T, C, H, W) uint8 -> a wandb video; with logging off, written to <key>.gif instead."""
        if self.run is None:
            if not self.print_disabled:
                return
            try:
                import imageio.v2 as imageio
                path = f'{key.replace("/", "_")}.gif'
                a = np.asarray(frames)
                imageio.mimsave(path, [f.transpose(1, 2, 0) if f.ndim == 3 else f for f in a], duration=1.0 / fps)
                print(f"  [{key}] -> {path}")
            except Exception as e:                        # noqa: BLE001
                print(f"  [{key}] video skipped: {e}")
            return
        self.log({key: self.video(frames, fps=fps)}, step=step)

    def log_table(self, key: str, rows: list[dict]) -> None:
        if self.run is None or not rows:
            return
        cols = list(rows[0])
        self.run.log({key: self._wandb.Table(columns=cols, data=[[r.get(c) for c in cols] for r in rows])})

    def finish(self) -> None:
        if self.run is not None:
            self.run.finish()

