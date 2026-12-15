"""The shared perception-distortion plot of the figure (assets/pd_figure/assets/plot.svg, plot.json).

One coordinate system: distortion to the right, perceptual quality upwards.
  measured   the models of the paper's weight sweep (assets/results/render_weight/render_weight.json, withheld slices,
             validation): distortion from PSNR, perceptual quality from LPIPS, placed in proportion to the values;
             the frontier joins the weights no other weight beats in both (Pareto), w_max = 25 is drawn off it
  schematic  at both ends of the frontier, the posterior of one slice in anatomy space: the true posterior p(x | y),
             identical at both ends (dashed), overlaid by the modelled one. Perception end (w_max = 5): it fits the
             true one closely. Distortion end (w_max = 50): the same shape contracted towards the posterior mean by
             alpha = sqrt(var_50 / var_5), the measured variance between samples (variance_decomposition.json)
plot.json: figure-fraction anchors for the layout (the SVG has an opaque page, so its box is the figure).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.interpolate import PchipInterpolator  # noqa: E402

OUT = Path('assets/pd_figure/assets')
NAVY, BLUE, MUTED = '#003359', '#0065BD', '#5B6770'
TEAL, TEAL_D = '#14A3A8', '#0B6E73'
PURPLE, PURPLE_D = '#8E6BD8', '#5A3E9E'
W_IN, H_IN = 9.0, 6.6
AX = (0.07, 0.10, 0.90, 0.86)
WEIGHTS = [('5', 'h2_rs5'), ('12.5', 'h2_rs12p5'), ('25', 'h2_rs25'), ('50', 'h2_latest')]
HDR = (0.90, 0.60, 0.30)


def banana(U, V, r0=0.62, sr=0.10, th0=105.0, sth=0.78, cx=0.04, cy=-0.30):
    """An unnormalised kidney-shaped density on a grid (illustration of a curved posterior): mass along an arc of
    radius r0 around (cx, cy), centred at the angle th0 (degrees); its mean lies inside the arc, off the ridge."""
    du, dv = U - cx, V - cy
    r = np.hypot(du, dv)
    th = np.angle(np.exp(1j * (np.arctan2(dv, du) - np.radians(th0))))
    return np.exp(-0.5 * (((r - r0) / sr) ** 2 + (th / sth) ** 2))


def levels(Z, probs):
    z = np.sort(Z.ravel())[::-1]
    c = np.cumsum(z) / z.sum()
    return sorted(float(z[np.searchsorted(c, p)]) for p in probs)


def blob_pair(fig, rect, model, colour, dark, mean_marker):
    """Inset axes at rect (figure fraction): the true posterior (dashed) and a modelled one (filled)."""
    ax = fig.add_axes(rect)
    ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.axis('off'); ax.patch.set_alpha(0)
    g = np.linspace(-1, 1, 400)
    U, V = np.meshgrid(g, g)
    gt = banana(U, V)
    ax.contourf(U, V, gt, levels=[levels(gt, HDR)[0], gt.max() * 2], colors=['#DCE8F4'], alpha=0.9, zorder=1)
    for k, lv in enumerate(levels(model, HDR)):
        ax.contourf(U, V, model, levels=[lv, model.max() * 2], colors=[colour], alpha=(0.16, 0.24, 0.34)[k], zorder=2)
    ax.contour(U, V, model, levels=levels(model, HDR), colors=[dark], linewidths=[0.8, 1.0, 1.3], zorder=3)
    ax.contour(U, V, gt, levels=levels(gt, (0.90, 0.40)), colors=[NAVY], linewidths=[1.1, 1.3], linestyles=[(0, (4, 2.5))], zorder=4)
    if mean_marker is not None:
        ax.plot(*mean_marker, marker='+', ms=11, mew=1.8, color=NAVY, zorder=5)
    return ax


def main():
    rw = json.load(open('assets/results/render_weight/render_weight.json'))
    vd = json.load(open('assets/results/render_weight/variance_decomposition.json'))
    pts = {w: dict(psnr=rw[k]['psnr_holdout'], lpips=rw[k]['lpips_holdout'], fid=rw[k]['fid_holdout'], var=vd[w]['var']) for w, k in WEIGHTS}
    p_lo, p_hi = pts['5']['psnr'], pts['50']['psnr']
    l_lo, l_hi = min(p['lpips'] for p in pts.values()), max(p['lpips'] for p in pts.values())
    X = lambda psnr: 0.41 + 0.19 * (p_hi - psnr) / (p_hi - p_lo)                       # noqa: E731  more distortion: right
    Y = lambda lp: 0.39 + 0.23 * (l_hi - lp) / (l_hi - l_lo)                           # noqa: E731  better LPIPS: up
    plt.rcParams.update({'font.family': 'Liberation Sans', 'svg.fonttype': 'path'})
    fig = plt.figure(figsize=(W_IN, H_IN))
    fig.patch.set_facecolor('white')
    ax = fig.add_axes(AX)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.patch.set_alpha(0)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(NAVY); ax.spines[s].set_linewidth(1.1)
    ax.set_xticks([]); ax.set_yticks([])
    ax.plot(1, 0, '>', color=NAVY, transform=ax.transAxes, clip_on=False, ms=7)
    ax.plot(0, 1, '^', color=NAVY, transform=ax.transAxes, clip_on=False, ms=7)
    # measured: the Pareto frontier of the weight sweep, and the dominated weight
    xy = {w: (X(p['psnr']), Y(p['lpips'])) for w, p in pts.items()}
    front = [w for w in pts if not any(pts[o]['psnr'] >= pts[w]['psnr'] and pts[o]['lpips'] <= pts[w]['lpips'] and o != w for o in pts)]
    fx = sorted(xy[w][0] for w in front)
    fy = [xy[w][1] for w in sorted(front, key=lambda w: xy[w][0])]
    xs = np.linspace(fx[0], fx[-1], 200)
    ax.plot(xs, PchipInterpolator(fx, fy)(xs), color=NAVY, lw=2.2, solid_capstyle='round', zorder=3)
    for w in pts:
        on = w in front
        ax.scatter(*xy[w], s=70 if on else 46, c=NAVY if on else 'white', edgecolors=NAVY, linewidths=1.6, zorder=4)
    # schematic: the posterior of one slice at both ends
    alpha = float(np.sqrt(pts['50']['var'] / pts['5']['var']))
    g = np.linspace(-1, 1, 400)
    U, V = np.meshgrid(g, g)
    gt = banana(U, V)
    m = (float((U * gt).sum() / gt.sum()), float((V * gt).sum() / gt.sum()))            # mean of the illustrated true posterior
    close = banana(U, V, r0=0.605, sr=0.095, th0=101.0, sth=0.74, cx=0.07, cy=-0.32)
    contracted = banana(m[0] + (U - m[0]) / alpha, m[1] + (V - m[1]) / alpha)
    bw, bh = 0.33, 0.33 * W_IN / H_IN
    r_perc = (AX[0] + AX[2] * 0.635, AX[1] + AX[3] * 0.50, bw, bh)
    r_dist = (AX[0] + AX[2] * 0.015, AX[1] + AX[3] * 0.005, bw, bh)
    blob_pair(fig, r_perc, close, TEAL, TEAL_D, None)
    blob_pair(fig, r_dist, contracted, PURPLE, PURPLE_D, m)
    to_fig = lambda p: tuple(float(v) for v in fig.transFigure.inverted().transform(ax.transData.transform(p)))   # noqa: E731
    # dotted leaders from the end points to their illustrations
    for w, r in (('5', r_perc), ('50', r_dist)):
        cx, cy = r[0] + r[2] / 2, r[1] + r[3] / 2
        tx, ty = ax.transData.inverted().transform(fig.transFigure.transform((cx, cy)))
        px, py = xy[w]
        ax.plot([px, px + 0.55 * (tx - px)], [py, py + 0.55 * (ty - py)], color=MUTED, lw=1.0, ls=(0, (1.5, 2.5)), zorder=2)
    fig.savefig(OUT / 'plot.svg')
    fig.savefig(OUT / 'plot.png', dpi=300)
    out = dict(size_in=[W_IN, H_IN], axes=AX, points={w: dict(fig=to_fig(xy[w]), on_frontier=w in front, **pts[w]) for w in pts},
               blobs=dict(perception=r_perc, distortion=r_dist), alpha=alpha, mean_in_blob=m,
               origin=to_fig((0, 0)), x_end=to_fig((1, 0)), y_end=to_fig((0, 1)))
    json.dump(out, open(OUT / 'plot.json', 'w'), indent=1)
    print(json.dumps({k: out[k] for k in ('points', 'alpha')}, indent=1))


if __name__ == '__main__':
    main()
