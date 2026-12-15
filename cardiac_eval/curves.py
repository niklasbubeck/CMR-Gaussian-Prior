"""
Learning curves of a run as a PNG (learning_curves.png), redrawn from its CSV logs whenever they grow (evaluations,
end of training), so they are on disk without W&B. One panel per quantity, each with the columns of the logs that have
it:

  training     loss, batch PSNR (training: mean +- std over the logged steps / epochs; metalearn: at theta and
               before the last inner step), gradient norm, code norm, learning rates
  evaluation   PSNR, SSIM (fitted SAX slices, held-out slices, LA views, whole volume; metalearn validation at theta
               and after the inner loop), FID, KID; fine-tuning: against the fitting step, one line per training
               checkpoint
  volume       whole-subject PSNR (SAX, LA) of the video subjects, one line per subject and rendering
  time         training loss and evaluation PSNR / SSIM against the optimisation time (train_seconds: training only,
               evaluations excluded)
  cohort       a single_subject cohort (plot_cohort): mean +- std over the subjects of the training loss / batch PSNR
               and of every evaluation metric, against the step and the mean optimisation time

Evaluation steps grow in powers of 2, so step axes are symmetric-log. Drawn with matplotlib's object API (no pyplot
state), so it is safe next to training. Plotting never stops a run: the PNG is written to a temporary file and moved
into place (retried, since on Windows a viewer, preview pane or virus scan can hold the file for a moment), and any
failure only warns.
"""
import functools
import math
import os
import time
import warnings
from pathlib import Path

import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

PER_VIEW = ("_2ch", "_3ch", "_4ch")


def _read(path: Path) -> pd.DataFrame | None:
    try:
        df = pd.read_csv(path, dtype={"subject": str})
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return None
    return df if len(df) else None


def _cols(df: pd.DataFrame, keep) -> list[str]:
    return [c for c in df.columns if keep(c) and not c.endswith("_std") and not any(v in c for v in PER_VIEW)
            and pd.api.types.is_numeric_dtype(df[c]) and df[c].notna().any()]


def _panel(df, title, x, cols, hue=None, logx=False, logy=False):
    return dict(df=df, title=title, x=x, cols=cols, hue=hue, logx=logx, logy=logy) if cols and x in df else None


XLABEL = {"train_seconds": "optimisation time (s)", "train_seconds_mean": "optimisation time (s), mean over subjects"}


def _draw(path: Path, panels: list, title: str) -> None:
    panels = [p for p in panels if p]
    if not panels:
        return
    n = len(panels)
    ncol = min(3, n)
    nrow = math.ceil(n / ncol)
    fig = Figure(figsize=(5.2 * ncol, 3.5 * nrow), dpi=100)
    FigureCanvasAgg(fig)
    for i, p in enumerate(panels):
        ax = fig.add_subplot(nrow, ncol, i + 1)
        df, x = p["df"], p["x"]
        groups = [(None, df)] if p["hue"] is None else list(df.groupby(p["hue"], sort=True))
        n_lines = 0
        for hv, g in groups:
            g = g.sort_values(x)
            for c in p["cols"]:
                if not g[c].notna().any():
                    continue
                label = c if hv is None else f"{p['hue']} {hv}: {c}" if len(p["cols"]) > 1 else f"{p['hue']} {hv}"
                ax.plot(g[x], g[c], lw=1.2, marker="." if len(g) < 40 else None, label=label)
                std = c[:-5] + "_std" if c.endswith("_mean") else None
                if std in g and g[std].notna().any():
                    ax.fill_between(g[x], g[c] - g[std], g[c] + g[std], alpha=0.2, lw=0)
                n_lines += 1
        if p["logx"]:
            ax.set_xscale("symlog", linthresh=1)
        if p["logy"]:
            ax.set_yscale("log")
        ax.set_title(p["title"], fontsize=10)
        ax.set_xlabel(XLABEL.get(x, x))
        ax.grid(alpha=0.3)
        if n_lines > 1:
            ax.legend(fontsize=6, ncol=1 if n_lines < 8 else 2)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.png")
    err = None
    for attempt in range(6):
        try:
            fig.savefig(tmp)
            os.replace(tmp, path)
            return
        except OSError as e:                              # file held by another process: wait and retry
            err = e
            time.sleep(0.25 * (attempt + 1))
    warnings.warn(f"learning curves not written ({path}: {err})", stacklevel=2)


def _never_fail(fn):
    """Plotting must not stop training: any error becomes a warning."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            fn(*args, **kwargs)
        except Exception as e:                            # noqa: BLE001
            warnings.warn(f"learning curves not drawn: {type(e).__name__}: {e}", stacklevel=2)
    return wrapper


def _training_panels(df, x):
    return [_panel(df, "training loss", x, _cols(df, lambda c: c == "loss_mean"), logy=True),
            _panel(df, "training batch PSNR (dB)", x, _cols(df, lambda c: c.startswith("psnr") and c.endswith("_mean"))),
            _panel(df, "gradient norm", x, _cols(df, lambda c: c == "grad_norm_mean"), logy=True),
            _panel(df, "code norm", x, _cols(df, lambda c: c == "code_norm_mean")),
            _panel(df, "learning rate", x, _cols(df, lambda c: c.startswith("lr") or c == "inner_lr_mean"), logy=True)]


def _eval_panels(df, x, label, hue=None, logx=False):
    return [_panel(df, f"{label} PSNR (dB)", x, _cols(df, lambda c: c.startswith("psnr")), hue, logx),
            _panel(df, f"{label} SSIM", x, _cols(df, lambda c: c.startswith("ssim")), hue, logx),
            _panel(df, f"{label} LPIPS", x, _cols(df, lambda c: c.startswith("lpips")), hue, logx),
            _panel(df, f"{label} FID", x, _cols(df, lambda c: c.startswith("fid")), hue, logx),
            _panel(df, f"{label} KID", x, _cols(df, lambda c: c.startswith("kid")), hue, logx),
            _panel(df, "fitting loss", x, _cols(df, lambda c: c == "fit_loss"), hue, logx, logy=True),
            _panel(df, "learning rate", x, _cols(df, lambda c: c.startswith("lr")), hue, logx, logy=True)]


@_never_fail
def plot_run(log_dir: Path, title: str = "") -> None:
    """<log_dir>/learning_curves.png from the logs in log_dir: log_train.csv (training), log_eval.csv
    (single_subject evaluations, against the step), log_val.csv (metalearn validation, against the epoch) and
    log_volume.csv (whole-subject PSNR of the video subjects)."""
    log_dir = Path(log_dir)
    panels = []
    tr = _read(log_dir / "log_train.csv")
    if tr is not None:
        panels += _training_panels(tr, "epoch" if "epoch" in tr else "step")
    if tr is not None:                                    # against the optimisation time (training only)
        panels.append(_panel(tr, "training loss vs time", "train_seconds", _cols(tr, lambda c: c == "loss_mean"),
                             logy=True))
    ev = _read(log_dir / "log_eval.csv")
    if ev is not None:
        panels += _eval_panels(ev, "step", "evaluation", logx=True)
        panels += [_panel(ev, "evaluation PSNR (dB) vs time", "train_seconds", _cols(ev, lambda c: c.startswith("psnr"))),
                   _panel(ev, "evaluation SSIM vs time", "train_seconds", _cols(ev, lambda c: c.startswith("ssim")))]
    va = _read(log_dir / "log_val.csv")
    if va is not None:
        panels += _eval_panels(va, "epoch", "validation")
    vo = _read(log_dir / "log_volume.csv")
    if vo is not None:
        panels.append(_panel(vo, "whole-subject PSNR (dB)", "epoch", _cols(vo, lambda c: c.startswith("psnr")),
                             hue="subject"))
    _draw(log_dir / "learning_curves.png", panels, title or log_dir.name)


@_never_fail
def plot_cohort(run_dir: Path, title: str = "") -> None:
    """<run_dir>/learning_curves.png of a single_subject cohort: mean +- std over the subjects at every step of the
    training loss and batch PSNR (metrics_train.csv) and of the evaluation metrics (metrics.csv), the evaluation
    PSNR / SSIM also against the mean optimisation time, the learning rate(s) and the pooled FID / KID
    (metrics_pooled.csv)."""
    run_dir = Path(run_dir)
    tr, ev = _read(run_dir / "metrics_train.csv"), _read(run_dir / "metrics.csv")
    panels = []
    if tr is not None:
        panels += [_panel(tr, "training loss (mean +- std over subjects)", "step", ["loss_mean"], logy=True),
                   _panel(tr, "training batch PSNR (dB)", "step", ["psnr_mean"])]
    if ev is not None:
        mean_of = lambda pre: _cols(ev, lambda c: c.startswith(pre) and c.endswith("_mean"))   # noqa: E731
        panels += [_panel(ev, "PSNR (dB): mean +- std over subjects", "step", mean_of("psnr"), logx=True),
                   _panel(ev, "SSIM: mean +- std over subjects", "step", mean_of("ssim"), logx=True),
                   _panel(ev, "PSNR (dB) vs time", "train_seconds_mean", mean_of("psnr")),
                   _panel(ev, "SSIM vs time", "train_seconds_mean", mean_of("ssim")),
                   _panel(ev, "LPIPS: mean +- std over subjects", "step", mean_of("lpips"), logx=True)]
    if tr is not None:
        panels.append(_panel(tr, "learning rate", "step", _cols(tr, lambda c: c.startswith("lr")), logy=True))
    po = _read(run_dir / "metrics_pooled.csv")
    if po is not None:                                    # metrics_pooled.csv (pooled_checkpoint_metrics)
        panels += [_panel(po, "FID pooled over subjects (checkpoints)", "step",
                          _cols(po, lambda c: c.startswith("fid")), logx=True),
                   _panel(po, "KID pooled over subjects (checkpoints)", "step",
                          _cols(po, lambda c: c.startswith("kid")), logx=True)]
    _draw(run_dir / "learning_curves.png", panels, title or run_dir.name)


@_never_fail
def plot_finetune(out: Path, title: str = "") -> None:
    """<out>/learning_curves.png of a fine-tuning run: its metrics.csv against the fitting step, one line per training
    checkpoint (train_epoch)."""
    df = _read(Path(out) / "metrics.csv")
    if df is not None:
        _draw(Path(out) / "learning_curves.png", _eval_panels(df, "step", "fitted", hue="train_epoch", logx=True),
              title or Path(out).name)
