"""Movement of the Gaussian centres along the flow path: the training pairs (noise -> target under the run's prior
and coupling, flow/matching.py) and the trained sampler (prior noise -> sample, every Euler state). Shared by the
trainer (scripts/train_cardiac.py: training_pairs.png at the start, the path figures at every probe) and the analysis
scripts, so the figures are the same everywhere.

Centres in world mm: (normalised channel * std + mean) * length scale (60 mm). Per Gaussian:
  travel (training pairs)   |x_target - x_noise|: the straight path the flow-matching loss trains
  d_final(t)                |x_t - x_1| along the sampler
  speed(t)                  |x_{t+dt} - x_t| / dt
  path / net                summed step lengths / |x_1 - x_0|; path / net > 1 = a detour (crossing paths)

Figures: pairs_figure (training_pairs.png), movement_figure (distance to final / speed / path length),
snapshot_figure (the state at t = 0, 0.5, 0.8, 1), paths_figure (polylines coloured by t, x-y and x-z), paths_gif.
trajectories.npz: runs, subjects, t, sigma, coupling, X (R, S, T+1, K, 3) mm.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from ..flow.matching import couple_noise, prior_noise

PALETTE = ('#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948')
PROJ = (((0, 1), 'x, mm (LV -> RV)', 'y, mm'), ((0, 2), 'x, mm', 'z, mm (base -> apex)'))
# Fixed axis ranges of every spatial panel (snapshots, paths, GIF), the same for every run, so figures of different
# runs and steps compare directly; points outside (the far tail of a sigma-1 noise start) are clipped.
AXIS_LIM_MM = ((-150.0, 150.0), (-150.0, 150.0), (-60.0, 60.0))      # x, y, z (world mm)
RC = {'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#8a8984',
      'axes.labelcolor': '#52514e', 'xtick.color': '#52514e', 'ytick.color': '#52514e', 'axes.grid': True,
      'grid.color': '#e7e6e2', 'grid.linewidth': 0.6}


def label(coupling: str, sigma: float) -> str:
    if coupling == 'independent':
        return f'independent, sigma_xyz {sigma:g}' + (' (paper)' if sigma == 1 else '')
    return f'{coupling}, sigma_xyz {sigma:g}'


def _plt():
    import matplotlib
    import matplotlib.pyplot as plt
    return matplotlib, plt


# ------------------------------------------------------------------------------------------------ training pairs --
@torch.no_grad()
def pair_travel(Z: torch.Tensor, std: torch.Tensor, length_scale_mm: float, arms: dict, draws: int = 2,
                seed: int = 0) -> dict:
    """Centre travel (mm) of the training pairs: Z (S, K, C) normalised targets; arms {name: (coupling, sigma)} or
    {name: (coupling, cfg)} (a run's config: its noise_scale_xyz and prior_xyz), each drawn with the trainer's own
    prior_noise / couple_noise. -> {name: (S * draws * K,) mm}."""
    w = std[:3].float()
    out = {}
    for name, (coupling, sigma) in arms.items():
        g = torch.Generator().manual_seed(seed)
        d = []
        for _ in range(draws):
            ns = sigma if hasattr(sigma, 'noise_scale_xyz') else SimpleNamespace(noise_scale_xyz=sigma)
            eps = couple_noise(Z, prior_noise(None, ns, like=Z, generator=g), coupling, w)
            d.append(((Z[..., :3] - eps[..., :3]) * w).norm(dim=-1).flatten() * length_scale_mm)
        out[name] = torch.cat(d).numpy()
    return out


def pairs_figure(travel: dict, K: int, title: str = ''):
    matplotlib, plt = _plt()
    with plt.rc_context(RC):
        fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
        hi = max(np.percentile(v, 99.5) for v in travel.values())
        t = np.linspace(0, 1, 101)
        for c, (n, x) in zip(PALETTE, travel.items()):
            axs[0].hist(x, bins=np.linspace(0, hi, 70), histtype='step', lw=2, color=c, density=True,
                        label=f'{n} (median {np.median(x):.0f} mm)')
            axs[1].fill_between(t, (1 - t) * np.percentile(x, 10), (1 - t) * np.percentile(x, 90), color=c,
                                alpha=0.15, lw=0)
            axs[1].plot(t, (1 - t) * np.median(x), color=c, lw=2)
        axs[0].set(xlabel='centre travel, noise (t = 0) -> target (t = 1), mm', ylabel='density')
        axs[1].set(xlabel='t (0 = noise, 1 = data)', ylabel='distance to target, mm')
        axs[0].set_title('Training pairs: centre travel per Gaussian', loc='left', fontsize=9)
        axs[1].set_title('Distance to target along the path (median, 10-90 %)', loc='left', fontsize=9)
        axs[0].legend(frameon=False, fontsize=7)
        fig.suptitle(title or f'K = {K}', x=0.01, ha='left', fontsize=10)
        fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------------------------- sampled paths --
def sample_paths(denoiser, cond, cfg, ds, sid: str, kept, device, guidance_fn, seed: int, stats) -> np.ndarray:
    """Every Euler state of one sample (the probe's sampling: probe_world.sample_prior), centres in mm:
    (T+1, K, 3), t = 0 .. 1."""
    from .probe_world import sample_prior
    traj = []
    sample_prior(denoiser, cond, cfg, ds, ds.conditioning(sid), list(kept), device, guidance_fn, seed,
                 stats=stats, trajectory=traj)
    z = torch.stack([s[0].float() for s in traj])
    mean, std = (torch.as_tensor(x).float().cpu() for x in stats)
    return ((z[..., :3] * std[:3] + mean[:3]) * ds.length_scale_mm).numpy()


def path_stats(X: np.ndarray) -> dict:
    """X (S, T+1, K, 3) mm -> per-Gaussian arrays: d_final (S, T+1, K), speed (S, T, K), path / net (S * K,)."""
    T = X.shape[1] - 1
    step = np.linalg.norm(np.diff(X, axis=1), axis=-1)
    return dict(d_final=np.linalg.norm(X - X[:, -1:], axis=-1), speed=step * T, path=step.sum(1).ravel(),
                net=np.linalg.norm(X[:, -1] - X[:, 0], axis=-1).ravel())


def path_scalars(st: dict) -> dict:
    T = st['d_final'].shape[1] - 1
    return dict(path_median_mm=float(np.median(st['path'])), path_p90_mm=float(np.percentile(st['path'], 90)),
                net_median_mm=float(np.median(st['net'])), net_p90_mm=float(np.percentile(st['net'], 90)),
                tortuosity_median=float(np.median(st['path'] / np.maximum(st['net'], 1e-3))),
                d_final_t05_median_mm=float(np.median(st['d_final'][:, T // 2])),
                d_final_t08_median_mm=float(np.median(st['d_final'][:, int(0.8 * T)])),
                frac_net_lt_20mm=float((st['net'] < 20).mean()))


def movement_figure(res: dict, t: np.ndarray, title: str = ''):
    """res {name: path_stats}: distance to final position and speed over t, path-length histogram."""
    matplotlib, plt = _plt()
    with plt.rc_context(RC):
        fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
        hi = max(np.percentile(v['path'], 99) for v in res.values())
        for c, (n, v) in zip(PALETTE, res.items()):
            d = v['d_final'].transpose(1, 0, 2).reshape(len(t), -1)
            axs[0].fill_between(t, np.percentile(d, 10, 1), np.percentile(d, 90, 1), color=c, alpha=0.12, lw=0)
            axs[0].plot(t, np.median(d, 1), color=c, lw=2, label=n)
            sp = v['speed'].transpose(1, 0, 2).reshape(len(t) - 1, -1)
            axs[1].plot(t[:-1], np.median(sp, 1), color=c, lw=2)
            axs[2].hist(v['path'], bins=np.linspace(0, hi, 70), histtype='step', lw=2, color=c, density=True)
        axs[0].set(xlabel='t (0 = prior noise, 1 = sample)', ylabel='centre distance to its final position, mm')
        axs[1].set(xlabel='t', ylabel='centre speed, mm per unit t')
        axs[2].set(xlabel=f'path length over the {len(t) - 1} Euler steps, mm', ylabel='density')
        for ax, ttl in zip(axs, ('Distance to final position (median, 10-90 %)', 'Median centre speed',
                                 'Path length per Gaussian')):
            ax.set_title(ttl, fontsize=9, loc='left')
        axs[0].legend(frameon=False, fontsize=7)
        if title:
            fig.suptitle(title, x=0.01, ha='left', fontsize=10)
        fig.tight_layout()
    return fig


# ------------------------------------------------------------------------------------------- what is drawn --
# Legibility at K = 1024 / 4096: the dot figures (snapshots, paths, GIF) draw every Gaussian only up to SLAB_FROM_K;
# above, 'auto' restricts each projection to the Gaussians whose FINAL centre (t = 1) lies in a thick slab of world
# space across the projection -- x-y panels: |z - z0| <= slab / 2 (a short-axis section), x-z panels: |y - y0| <=
# slab / 2 -- with z0 / y0 the median final centre over all runs of the figure, so every column cuts the same slab.
# At most max_dots per panel (a random subset of the slab); paths are a random subset of what is visible. The path
# statistics in the titles stay medians over ALL Gaussians.
SLAB_FROM_K = 300
SELECT = ('auto', 'all', 'slab', 'random')


def visible(X: dict, select: str = 'auto', slab_mm: float = 10.0, max_dots: int = 600, seed: int = 0):
    """X {name: (T+1, K, 3)} -> ({name: [indices of the x-y panel, indices of the x-z panel]}, [note per panel row])."""
    if select not in SELECT:
        raise ValueError(f'select {select!r}: one of {SELECT}')
    K = next(iter(X.values())).shape[1]
    mode = select if select != 'auto' else ('slab' if K > SLAB_FROM_K else 'all')
    rng = np.random.default_rng(seed)
    out, notes = {n: [] for n in X}, []
    for (u, v), _, _ in PROJ:
        w = 3 - u - v                                   # the axis across the panel
        if mode == 'slab':
            c = float(np.median(np.concatenate([x[-1, :, w] for x in X.values()])))
            for n, x in X.items():
                out[n].append(np.flatnonzero(np.abs(x[-1, :, w] - c) <= slab_mm / 2))
            notes.append(f"final centre in the {slab_mm:g} mm slab {'xyz'[w]} = {c:.0f} +- {slab_mm / 2:g} mm")
        else:
            for n in X:
                out[n].append(np.arange(K))
            notes.append('all Gaussians' if mode == 'all' else f'a random {min(max_dots, K)} of {K}')
        for n in X:
            if len(out[n][-1]) > max_dots:
                out[n][-1] = np.sort(rng.choice(out[n][-1], max_dots, replace=False))
    return out, notes


def snapshot_figure(example: dict, t: np.ndarray, title: str = '', ts=(0.0, 0.5, 0.8, 1.0), select: str = 'auto',
                    slab_mm: float = 10.0, max_dots: int = 600):
    """example {name: (T+1, K, 3)}: the sampler state at a few t (colour) over the final sample (grey), x-y
    (the visible set of the x-y panels: visible())."""
    matplotlib, plt = _plt()
    vis, notes = visible(example, select, slab_mm, max_dots)
    K = next(iter(example.values())).shape[1]
    with plt.rc_context(RC):
        R = len(example)
        fig, axs = plt.subplots(R, len(ts), figsize=(9, 2.3 * R + 0.6), sharex=True, sharey=True, squeeze=False)
        for r, (c, (n, X)) in enumerate(zip(PALETTE, example.items())):
            idx = vis[n][0]
            for j, tv in enumerate(ts):
                ax = axs[r, j]
                k = int(round(tv * (len(t) - 1)))
                ax.scatter(X[-1, idx, 0], X[-1, idx, 1], s=3, color='#c3c2b7', lw=0)
                ax.scatter(X[k, idx, 0], X[k, idx, 1], s=5, color=c, lw=0)
                ax.set_xlim(AXIS_LIM_MM[0]); ax.set_ylim(AXIS_LIM_MM[1]); ax.set_aspect('equal')
                ax.grid(False)
                if r == 0:
                    ax.set_title(f't = {tv}', fontsize=9)
                if j == 0:
                    ax.set_ylabel(f'{n}\ny, mm', fontsize=7)
                    ax.text(0.02, 0.98, f'{len(idx)} of {K}', transform=ax.transAxes, va='top', fontsize=6,
                            color='#52514e')
                if r == R - 1:
                    ax.set_xlabel('x, mm')
        fig.suptitle((title or 'Sampler state at t (colour) vs the final sample (grey)') + f'\nshown: {notes[0]}',
                     x=0.01, ha='left', fontsize=10)
        fig.tight_layout()
    return fig


def paths_figure(X: dict, labels: dict, title: str, n: int = 80, seed: int = 0, select: str = 'auto',
                 slab_mm: float = 10.0, max_dots: int = 600):
    """X {name: (T+1, K, 3) mm} of one subject; labels {name: str}. Columns: runs; rows: x-y and x-z. Of the visible
    Gaussians (visible(): all, or a slab at large K), a random n as polylines coloured by t; open circle = start,
    dot = end; grey: the visible final centres."""
    matplotlib, plt = _plt()
    from matplotlib.collections import LineCollection
    names = list(X)
    K = next(iter(X.values())).shape[1]
    T = next(iter(X.values())).shape[0] - 1
    t = np.linspace(0, 1, T + 1)
    vis, notes = visible(X, select, slab_mm, max_dots, seed)
    rng = np.random.default_rng(seed)
    lim = AXIS_LIM_MM
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list('t', ['#cfe0f5', '#2a78d6', '#0d2f5e'])
    rc = {**RC, 'axes.grid': False, 'axes.spines.top': True, 'axes.spines.right': True}
    with plt.rc_context(rc):
        R = len(names)
        fig, axs = plt.subplots(2, R, figsize=(max(2.9 * R + 0.6, 5.0), 6.6), squeeze=False)
        for col, nm in enumerate(names):
            Xi = X[nm]
            sc = path_scalars(path_stats(Xi[None]))
            for row, ((u, v), xl, yl) in enumerate(PROJ):
                ax = axs[row, col]
                idx = vis[nm][row]
                pick = np.sort(rng.choice(idx, min(n, len(idx)), replace=False)) if len(idx) else idx
                ax.scatter(Xi[-1, idx, u], Xi[-1, idx, v], s=3, color='#d6d5d0', lw=0, zorder=1)
                if len(pick):
                    P = Xi[:, pick][..., [u, v]]
                    segs = np.stack([P[:-1], P[1:]], 2).transpose(1, 0, 2, 3).reshape(-1, 2, 2)
                    lc = LineCollection(segs, cmap=cmap, norm=plt.Normalize(0, 1), linewidths=0.9, zorder=2)
                    lc.set_array(np.tile(t[:-1], len(pick)))
                    ax.add_collection(lc)
                    ax.scatter(P[0, :, 0], P[0, :, 1], s=9, facecolors='none', edgecolors='#8a8984', lw=0.6, zorder=3)
                    ax.scatter(P[-1, :, 0], P[-1, :, 1], s=7, color='#0d2f5e', lw=0, zorder=4)
                ax.text(0.02, 0.98, f'{len(idx)} of {K} shown, {len(pick)} as paths', transform=ax.transAxes,
                        va='top', fontsize=6, color='#52514e')
                ax.set_xlim(lim[u]); ax.set_ylim(lim[v]); ax.set_aspect('equal')
                ax.set_xlabel(xl)
                if col == 0:
                    ax.set_ylabel(yl)
                if row == 0:
                    ax.set_title(f"{labels.get(nm, nm)}\npath {sc['path_median_mm']:.0f} mm, net "
                                 f"{sc['net_median_mm']:.0f} mm, path/net {sc['tortuosity_median']:.2f}", fontsize=8)
        cb = fig.colorbar(matplotlib.cm.ScalarMappable(plt.Normalize(0, 1), cmap), ax=axs, fraction=0.012, pad=0.01)
        cb.set_label('t  (0 = prior noise, 1 = sample)')
        fig.suptitle(_wrap([title, f'shown, x-y: {notes[0]}', f'shown, x-z: {notes[1]}',
                            f'grey: their final centres; path / net: medians over all {K} Gaussians'],
                           fig.get_figwidth(), 9), x=0.01, y=1.0, ha='left', va='bottom', fontsize=9)
    return fig


def _wrap(lines, width_in: float, fontsize: float) -> str:
    """Lines wrapped to a figure width (inches) at a font size: ~1.9 characters per inch per point of 10."""
    import textwrap
    n = max(30, int(width_in * 13.5 * 10 / fontsize))
    return '\n'.join(textwrap.fill(ln, n) for ln in lines)


def paths_gif(X: dict, labels: dict, title: str, path: Path, trail: int = 6, fps: int = 10, select: str = 'auto',
              slab_mm: float = 10.0, max_dots: int = 600) -> Path:
    """The visible Gaussians (visible()) of one subject moving through t, runs side by side (columns), the x-y and
    the x-z projection (rows), the last `trail` Euler steps as a trail. labels {name: column title} (run_title)."""
    matplotlib, plt = _plt()
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.collections import LineCollection
    names = list(X)
    T1, K = next(iter(X.values())).shape[:2]
    t = np.linspace(0, 1, T1)
    vis, notes = visible(X, select, slab_mm, max_dots)
    lim = AXIS_LIM_MM
    R = len(names)
    rc = {**RC, 'axes.grid': False, 'axes.spines.top': True, 'axes.spines.right': True}
    with plt.rc_context(rc):
        fig, axs = plt.subplots(2, R, figsize=(max(3.3 * R + 0.4, 5.0), 7.6), squeeze=False)
        art = []
        for col, nm in enumerate(names):
            Xi = X[nm]
            sc = path_scalars(path_stats(Xi[None]))
            for row, ((u, v), xl, yl) in enumerate(PROJ):
                ax = axs[row, col]
                idx = vis[nm][row]
                ax.scatter(Xi[-1, idx, u], Xi[-1, idx, v], s=3, color='#d6d5d0', lw=0)
                tr = LineCollection([], colors='#9bbce6', linewidths=0.6)
                ax.add_collection(tr)
                dots = ax.scatter(Xi[0, idx, u], Xi[0, idx, v], s=5, color='#2a78d6', lw=0)
                ax.text(0.02, 0.98, f'{len(idx)} of {K} shown', transform=ax.transAxes, va='top', fontsize=6,
                        color='#52514e')
                ax.set_xlim(lim[u]); ax.set_ylim(lim[v]); ax.set_aspect('equal')
                ax.set_xlabel(xl)
                if col == 0:
                    ax.set_ylabel(yl)
                if row == 0:
                    ax.set_title(f"{labels.get(nm, nm)}\npath {sc['path_median_mm']:.0f} mm, net "
                                 f"{sc['net_median_mm']:.0f} mm, path/net {sc['tortuosity_median']:.2f}", fontsize=8)
                art.append((Xi[:, idx], (u, v), tr, dots))
        ttl = fig.suptitle('', x=0.01, ha='left', fontsize=10)
        foot = _wrap(['t = 0: prior noise, t = 1: sample', f'blue: Gaussian centres at t; light blue: their last '
                      f'{trail} Euler steps; grey: their final position (t = 1)', f'shown, x-y: {notes[0]}',
                      f'shown, x-z: {notes[1]}',
                      f'top: x-y (across the short axis); bottom: x-z (z base -> apex); path / net: medians over all '
                      f'{K} Gaussians'], fig.get_figwidth(), 7)
        n_foot = foot.count('\n') + 1
        fig.text(0.01, 0.005, foot, fontsize=7, color='#52514e', va='bottom')
        fig.set_figheight(fig.get_figheight() + 0.13 * n_foot)          # room for the footer
        H, W = fig.get_figheight(), fig.get_figwidth()
        # fixed margins (inches): tight_layout lets equal-aspect panels of different heights overlap
        fig.subplots_adjust(left=0.75 / W, right=1 - 0.15 / W, top=1 - 1.25 / H,
                            bottom=(0.13 * n_foot + 0.55) / H, hspace=0.45, wspace=0.3)

        def update(k):
            for Xv, (u, v), tr, dots in art:
                dots.set_offsets(Xv[k][:, [u, v]])
                P = Xv[max(0, k - trail):k + 1][..., [u, v]]
                tr.set_segments([P[:, g] for g in range(P.shape[1])] if k > 0 else [])
            ttl.set_text(f'{title}\nt = {t[k]:.2f}   (Euler step {k} of {T1 - 1})')
            return []

        path = Path(path)
        FuncAnimation(fig, update, frames=list(range(T1)) + [T1 - 1] * 12, blit=False).save(
            path, writer=PillowWriter(fps=fps), dpi=90)
    plt.close(fig)
    return path


def run_title(name: str, coupling: str, sigma: float, step=None) -> str:
    """The column title of a run in the path figures: its prior, folder name and training step."""
    return f'{label(coupling, sigma)}\n{name}' + (f', step {int(step)}' if step is not None and step >= 0 else '')


# ------------------------------------------------------------------------------------------------------- files --
def save_npz(path, runs, subjects, t, sigma, coupling, X, steps=None):
    """X (R, S, T+1, K, 3) mm; steps: each run's training step (-1 = unknown)."""
    np.savez_compressed(path, runs=np.array(runs), subjects=np.array(subjects), t=np.asarray(t),
                        sigma=np.asarray(sigma, dtype=float), coupling=np.array(coupling),
                        steps=np.asarray(steps if steps is not None else [-1] * len(runs), dtype=np.int64),
                        X=np.asarray(X, dtype=np.float32))


def load_npz(path) -> dict:
    z = np.load(path)
    R = len(z['runs'])
    return dict(runs=[str(r) for r in z['runs']], subjects=[str(s) for s in z['subjects']], t=z['t'],
                sigma=[float(s) for s in z['sigma']], coupling=[str(c) for c in z['coupling']], X=z['X'],
                steps=[int(x) for x in z['steps']] if 'steps' in z.files else [-1] * R)


def log_run_paths(X: np.ndarray, subjects, name: str, coupling: str, sigma: float, out_dir: Path,
                  gif: bool = True, n_paths: int = 80, step: int = -1, select: str = 'auto',
                  slab_mm: float = 10.0) -> tuple[dict, dict]:
    """One run's sampled paths X (S, T+1, K, 3) mm (the trainer, at a probe): trajectories.npz, the movement,
    snapshot and path figures (+ GIF) of the first subject into out_dir. -> (scalars, {key: file})."""
    import matplotlib.pyplot as plt
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0, 1, X.shape[1])
    save_npz(out_dir / 'trajectories.npz', [name], list(subjects), t, [sigma], [coupling], X[None], [step])
    st = path_stats(X)
    lab = {name: run_title(name, coupling, sigma, step)}
    files = {}
    for key, fig in (('traj_movement', movement_figure({name: st}, t, f'{name}: {lab[name]}, {len(subjects)} subjects')),
                     ('traj_snapshots', snapshot_figure({name: X[0]}, t, f'{name}, subject {subjects[0]}',
                                                        select=select, slab_mm=slab_mm)),
                     ('traj_paths', paths_figure({name: X[0]}, lab, f'Sampled centre paths, subject {subjects[0]}',
                                                 n=n_paths, select=select, slab_mm=slab_mm))):
        files[key] = out_dir / f'{key}.png'
        fig.savefig(files[key], dpi=130, bbox_inches='tight')
        plt.close(fig)
    if gif:
        files['traj_paths_gif'] = paths_gif({name: X[0]}, lab, f'Sampled centre paths, subject {subjects[0]}',
                                            out_dir / 'traj_paths.gif', select=select, slab_mm=slab_mm)
    return path_scalars(st), files
