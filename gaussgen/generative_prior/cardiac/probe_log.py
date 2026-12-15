"""The probe's metrics as a CSV and a learning-curve figure in the run folder (as the implicit baselines' log_val.csv /
learning_curves.png), next to W&B: <run>/log_probe.csv (step, split, metric, value; one row per probe metric) and
<run>/figures/probe_curves.png (PSNR / SSIM of the kept slices, the held-out slices and the long-axis views against
the step, train and val), redrawn at every probe.
"""
from __future__ import annotations

import csv
from pathlib import Path

PANELS = (('psnr', 'PSNR, kept (conditioning) slices'), ('psnr_holdout', 'PSNR, held-out slices'),
          ('psnr_la', 'PSNR, long-axis views'), ('ssim', 'SSIM, kept slices'),
          ('ssim_holdout', 'SSIM, held-out slices'), ('ssim_la', 'SSIM, long-axis views'))
SPLITS = {'train': '#2a78d6', 'val': '#eb6834', 'test': '#1baf7a'}


def append(path, step: int, rec: dict) -> None:
    """Rows (step, split, metric, value) of the probe record {'<split>/<metric>': value}."""
    path = Path(path)
    new = not path.exists()
    with open(path, 'a', newline='') as f:
        w = csv.writer(f)
        if new:
            w.writerow(['step', 'split', 'metric', 'value'])
        for k, v in rec.items():
            if '/' in k and isinstance(v, (int, float)):
                split, metric = k.split('/', 1)
                w.writerow([step, split, metric, v])


def read(path) -> dict:
    """{(split, metric): [(step, value), ...]} (a resumed run's re-logged steps: the last value wins)."""
    data: dict = {}
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            try:
                data.setdefault((r['split'], r['metric']), {})[int(r['step'])] = float(r['value'])
            except ValueError:
                continue
    return {k: sorted(v.items()) for k, v in data.items()}


def plot(path, out_png, title: str = '') -> None:
    import matplotlib
    import matplotlib.pyplot as plt
    data = read(path)
    rc = {'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#8a8984',
          'axes.labelcolor': '#52514e', 'xtick.color': '#52514e', 'ytick.color': '#52514e', 'axes.grid': True,
          'grid.color': '#e7e6e2', 'grid.linewidth': 0.6}
    with plt.rc_context(rc):
        fig, axs = plt.subplots(2, 3, figsize=(12, 6))
        for ax, (metric, ttl) in zip(axs.ravel(), PANELS):
            for split, c in SPLITS.items():
                pts = data.get((split, metric))
                if pts:
                    s, v = zip(*pts)
                    ax.plot(s, v, color=c, lw=2, marker='o', ms=3, label=split)
                lin = data.get((split, f'{metric}_linear'))
                if lin and split == 'val':                 # the interpolation reference of the held-out slices
                    ax.axhline(lin[-1][1], color=c, lw=1, ls='--', label=f'{split}: linear interpolation')
            ax.set_title(ttl, loc='left', fontsize=9)
            ax.set_xlabel('step')
            if ax.lines:
                ax.legend(frameon=False, fontsize=7)
        fig.suptitle(f'{title}: probe metrics (EMA weights, fixed subjects and seed)' if title else
                     'Probe metrics', x=0.01, ha='left', fontsize=10)
        fig.tight_layout()
        Path(out_png).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png, dpi=130)
        plt.close(fig)
