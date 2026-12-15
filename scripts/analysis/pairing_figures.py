"""Figures of the pairing ablation: why the last layers of the final model (Hungarian noise pairing) attend more widely
than those of its control with independent pairing (h2_final; the two differ only in cfg.noise_coupling).

    python scripts/analysis/pairing_figures.py
    -> assets/visuals/final/pairing_mechanism.{pdf,png}       main: training pairs, what is left to undo, attention,
                                                             the implied start
       assets/visuals/final/pairing_mechanism_app.{pdf,png}   appendix: attention per layer and t, share on image
                                                             tokens, sensitivity to moving a distant region
Data: runs/final_eval/pairing/ (scripts/analysis/pairing_mechanism.py, pairing_coherence.py).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_charts as C  # noqa: E402

D = Path('runs/final_eval/pairing')
C.OUT = Path('assets/visuals/final')
HEAD, SUB = '#000000', '#4D4D4D'
IND, HUN = '#8C8C8C', C.BLUE                                              # independent pairing: grey; Hungarian (ours): blue
NAMES = {'h2_final': 'Independent pairing', 'h2_ot': 'Hungarian pairing (final model)'}


def letter(ax, i, title=None, x=-0.02, left=False):
    ax.text(x, 1.04, f'({"abcdefgh"[i]})', transform=ax.transAxes, fontsize=7.5, weight='bold', ha='right', va='bottom', color=HEAD)
    if title:
        ax.text(0.03 if left else 0.5, 1.04, title, transform=ax.transAxes, fontsize=7, weight='bold', ha='left' if left else 'center', va='bottom', color=HEAD)


SPACE = json.load(open(D / 'attention_space.json')) if (D / 'attention_space.json').exists() else None   # pairing_attention_space.py


def dist_now(S, m, t):
    """Mean attention distance per layer between the CURRENT positions of the tokens (what the network sees;
    pairing_attention_space.py), else between their target positions (pairing_mechanism.py)."""
    if SPACE and m in SPACE and str(t) in SPACE[m]:
        return np.array(SPACE[m][str(t)]['current'])
    return mean_attn(S, m, t)


def mean_attn(S, m, t, key='dist'):
    return np.array([np.mean([s['attn'][m][str(t)][str(L)][key] for s in S]) for L in range(1, 13)])


def paths(ax, ex, coh, which, color, title):
    """Training pairs of the example subject in a mid-ventricular short-axis slab: an arrow from the noise each Gaussian
    is paired with (its start) to the Gaussian."""
    mus, lab = ex['mus_mm'], ex['label']
    zc = np.median(mus[lab > 0, 2]) if (lab > 0).any() else np.median(mus[:, 2])
    sl = np.flatnonzero(np.abs(mus[:, 2] - zc) < 6)
    rng = np.random.default_rng(0)
    pick = rng.choice(sl, min(70, len(sl)), replace=False)
    d = coh[which]
    st = mus - d
    ax.scatter(mus[sl, 0], mus[sl, 1], s=1.2, color='#BDBDBD', lw=0, zorder=1)
    ax.quiver(st[pick, 0], st[pick, 1], d[pick, 0], d[pick, 1], angles='xy', scale_units='xy', scale=1, color=color, width=0.006,
              headwidth=3.2, headlength=3.6, headaxislength=3.2, alpha=0.85, zorder=2)
    ax.scatter(mus[pick, 0], mus[pick, 1], s=3.5, color=color, lw=0, zorder=3)
    lim = 115
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect('equal')
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color('#BDBDBD'); s.set_linewidth(0.5)
    n = np.linalg.norm(d, axis=1).mean()
    ax.text(0.5, -0.04, f'{title}\nmean path {n:.0f} mm', transform=ax.transAxes, ha='center', va='top', fontsize=6, color=SUB, linespacing=1.0)


def main():
    C.style()
    R = json.load(open(D / 'pairing_mechanism.json')); S = R['subjects']
    K = json.load(open(D / 'coherence.json'))
    sid = R.get('example_sid') or next(p.stem.split('_')[1] for p in D.glob('example_*.npz'))
    ex = np.load(D / f'example_{sid}.npz'); coh = np.load(D / f'coherence_example_{sid}.npz')
    runs = [r['name'] for r in R['runs']]                                   # [independent, hungarian]
    col = {runs[0]: IND, runs[1]: HUN}

    fig = plt.figure(figsize=(C.W, 3.9))
    gs = fig.add_gridspec(2, 3, left=0.075, right=0.99, top=0.93, bottom=0.145, wspace=0.42, hspace=0.62)
    # (a) the training pairs
    ga = gs[0, 0].subgridspec(1, 2, wspace=0.06)
    a1, a2 = fig.add_subplot(ga[0, 0]), fig.add_subplot(ga[0, 1])
    paths(a1, ex, coh, 'independent', IND, 'Independent')
    paths(a2, ex, coh, 'ot_xyz', HUN, 'Hungarian')
    a1.text(-0.04, 1.04, '(a)', transform=a1.transAxes, fontsize=7.5, weight='bold', ha='right', va='bottom', color=HEAD)
    a1.text(1.03, 1.04, 'Training pairs', transform=a1.transAxes, fontsize=7, weight='bold', ha='center', va='bottom', color=HEAD)
    # (b) coherence of what is left to undo
    ax = fig.add_subplot(gs[0, 1])
    db = np.array(K['dbins_mm']); xc = (db[:-1] + db[1:]) / 2
    for c, cc, lab in (('independent', IND, 'Independent'), ('ot_xyz', HUN, 'Hungarian')):
        ax.plot(xc, K[c]['coherence'], color=cc, lw=1.3, marker='o', ms=2.6, mec='white', mew=0.4,
                label=f"{lab} ($|\\delta|$ = {K[c]['unpredictable_mm']:.0f} mm)")
    ax.axhline(0, color='#BDBDBD', lw=0.6, zorder=0)
    ax.set_xlabel('distance between two Gaussians (mm)'); ax.set_ylabel(r'$\cos(\delta_i, \delta_j)$')
    ax.set_xlim(0, 150); ax.grid(axis='y', color=C.LIGHT, lw=0.4); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=5.6, loc='upper right', handlelength=1.4)
    letter(ax, 1, 'Neighbours deviate together')
    # (c) visibility against the context radius
    ax = fig.add_subplot(gs[0, 2])
    rr = np.array(K['radii_mm']); keep = rr > 5                              # within 5 mm a Gaussian has no neighbour: nothing to compare
    for c, cc, lab in (('independent', IND, 'Independent'), ('ot_xyz', HUN, 'Hungarian')):
        m, lo, hi = [np.array(K[c][k])[keep] for k in ('visibility_median', 'visibility_q25', 'visibility_q75')]
        ax.fill_between(rr[keep], lo, hi, color=cc, alpha=0.18, lw=0)
        ax.plot(rr[keep], m, color=cc, lw=1.3, marker='o', ms=2.6, mec='white', mew=0.4, label=lab)
        x90 = np.interp(0.9, m, rr[keep])                                    # the radius at which 90 % is visible
        ax.plot([x90], [0.9], marker='v', ms=3.5, color=cc, zorder=5)
        left_ = c == 'independent'                                            # left of its marker: clear of the other curve
        ax.annotate(f'{x90:.0f} mm', (x90, 0.9), textcoords='offset points', xytext=(-5, 3) if left_ else (4, -4), fontsize=5.6, color=SUB,
                    ha='right' if left_ else 'left', va='bottom' if left_ else 'top')
    ax.axhline(0.9, color=SUB, lw=0.5, ls=(0, (3, 1.5)), zorder=0)
    ax.set_xscale('log'); ax.set_xticks([10, 20, 40, 80]); ax.set_xticklabels(['10', '20', '40', '80']); ax.minorticks_off()
    ax.set_xlabel('context radius $r$ (mm)'); ax.set_ylabel(r'share of $\delta$ visible within $r$')
    ax.set_ylim(0.5, 1.02); ax.grid(axis='y', color=C.LIGHT, lw=0.4); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=5.6, loc='lower right', handlelength=1.4)
    letter(ax, 2, 'How far a model must look')
    # (d) attention per layer late in sampling
    ax = fig.add_subplot(gs[1, 0])
    t9 = 0.9
    for m in runs:
        ax.plot(range(1, 13), dist_now(S, m, t9), color=col[m], lw=1.3, marker='o', ms=2.6, mec='white', mew=0.4, label=NAMES[m])
    uni = np.mean([s['attn'][runs[0]][str(t9)]['1'].get('dist_uniform', 93.6) for s in S]) if 'dist_uniform' in S[0]['attn'][runs[0]][str(t9)]['1'] else 93.6
    ax.axhline(uni, color='#BDBDBD', lw=0.6, ls=(0, (3, 1.5)), zorder=0)
    ax.text(12.3, uni, 'uniform', fontsize=5.4, color=SUB, ha='right', va='bottom')
    ax.set_xticks([1, 3, 6, 9, 12]); ax.set_xlabel('layer'); ax.set_ylabel('attention distance (mm)')
    ax.set_ylim(0, 100); ax.grid(axis='y', color=C.LIGHT, lw=0.4); ax.set_axisbelow(True)
    letter(ax, 3, f'Attention at t = {t9}')
    # (e) the last two layers across t
    ax = fig.add_subplot(gs[1, 1])
    ts = R['ts']
    for m in runs:
        for L, ls, lw in ((12, '-', 1.3), (11, (0, (3, 1.5)), 0.9)):
            ax.plot(ts, [dist_now(S, m, t)[L - 1] for t in ts], color=col[m], lw=lw, ls=ls,
                    marker='o' if L == 12 else None, ms=2.6, mec='white', mew=0.4)
    from matplotlib.lines import Line2D
    ax.legend([Line2D([], [], color=SUB, lw=1.3), Line2D([], [], color=SUB, lw=0.9, ls=(0, (3, 1.5)))], ['layer 12', 'layer 11'],
              frameon=False, fontsize=5.6, loc='upper right', handlelength=1.8)
    ax.set_xlabel('t (0 = noise, 1 = data)'); ax.set_ylabel('attention distance (mm)'); ax.set_ylim(0, 100); ax.set_xlim(0.05, 1.02)
    ax.grid(axis='y', color=C.LIGHT, lw=0.4); ax.set_axisbelow(True)
    letter(ax, 4, 'Last layers along the path')
    # (f) where the model thinks each Gaussian started (t = 1)
    ax = fig.add_subplot(gs[1, 2])
    tgt = {runs[0]: R.get('independent_target_travel_mm'), runs[1]: np.mean([s['noise']['reference']['travel_mm'] for s in S])}
    mod = {m: np.mean([s['noise'][m]['travel_mm'] for s in S]) for m in runs}
    x = np.arange(2)
    for i, m in enumerate(runs):
        ax.bar(i - 0.19, tgt[m], 0.36, color='white', edgecolor=col[m], hatch='////', lw=0.8)
        ax.bar(i + 0.19, mod[m], 0.36, color=col[m])
        for dx, v in ((-0.19, tgt[m]), (0.19, mod[m])):
            ax.text(i + dx, v + 1.5, f'{v:.0f}', ha='center', va='bottom', fontsize=5.6, color=SUB)
    ax.set_xticks(x); ax.set_xticklabels(['Independent', 'Hungarian'])
    ax.set_ylabel('distance Gaussian → start (mm)'); ax.set_ylim(0, 80)
    from matplotlib.patches import Patch
    ax.legend([Patch(facecolor='white', edgecolor=SUB, hatch='////', lw=0.8), Patch(facecolor=SUB)], ['optimal estimate', "model's estimate"],
              frameon=False, fontsize=5.6, loc='upper right', handlelength=1.4)
    ax.grid(axis='y', color=C.LIGHT, lw=0.4); ax.set_axisbelow(True)
    letter(ax, 5, 'Implied start at t = 1')
    h = [Line2D([], [], color=col[m], lw=1.3, marker='o', ms=2.6, mec='white', mew=0.4) for m in runs]
    fig.legend(h, [NAMES[m] for m in runs], loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02), fontsize=6.5, handlelength=1.8)
    C.save(fig, 'pairing_mechanism')

    # ---------------------------------------------------------------- appendix
    # (a) the training pairs in 3D (world coordinates), (b, c) attention distance per layer and t, every cell written,
    # (d) moving a distant region: four panels of one width
    from mpl_toolkits.mplot3d.art3d import Line3DCollection
    fig = plt.figure(figsize=(C.W, 2.35))
    gs = fig.add_gridspec(1, 3, left=0.035, right=0.995, top=0.88, bottom=0.16, wspace=0.38, width_ratios=[0.85, 1.2, 0.95])   # (a) is as high as it is wide
    # (a): independent above, Hungarian below
    mus3 = coh['mus']; pick3 = np.random.default_rng(0).choice(len(mus3), 70, replace=False)
    ga = gs[0, 0].subgridspec(2, 1, hspace=0.05)
    for j, key in enumerate(('independent', 'ot_xyz')):
        d = coh[key]; st3 = mus3 - d; colr = IND if key == 'independent' else HUN
        ax = fig.add_subplot(ga[j, 0], projection='3d')
        ax.scatter(*mus3.T, s=0.25, color='#D0D0D0', lw=0, depthshade=False)
        ax.add_collection3d(Line3DCollection(np.stack([st3[pick3], mus3[pick3]], 1), colors=colr, linewidths=0.4, alpha=0.85))
        ax.plot(*mus3[pick3].T, ls='', marker='o', ms=1.2, color=colr, mew=0)
        ax.set_xlim(-115, 115); ax.set_ylim(-115, 115); ax.set_zlim(-70, 70); ax.set_box_aspect((1, 1, 0.6), zoom=0.95)
        ax.view_init(elev=22, azim=-125)
        ax.set_xticks([-100, 0, 100]); ax.set_yticks([-100, 0, 100]); ax.set_zticks([-50, 50])
        ax.tick_params(axis='both', which='major', labelsize=3.6, pad=-4, colors=SUB, length=1.2)
        for a3, lab3 in ((ax.xaxis, 'x (mm)'), (ax.yaxis, 'y (mm)'), (ax.zaxis, 'z (mm)')):
            a3.pane.set_facecolor('#F2F4F7'); a3.pane.set_edgecolor('#D9D9D9'); a3.line.set_color('#9A9A9A'); a3.line.set_linewidth(0.4)
            a3.set_label_text(lab3, fontsize=4.0, color=SUB); a3.labelpad = -11
            a3._axinfo['tick']['inward_factor'] = 0.0; a3._axinfo['tick']['outward_factor'] = 0.2
        ax.grid(False)
        ax.text2D(1.0, 0.86, ('Independent' if key == 'independent' else 'Hungarian') + f'\n{np.linalg.norm(d, axis=1).mean():.0f} mm path',
                  transform=ax.transAxes, ha='right', va='top', fontsize=4.8, color=SUB, linespacing=1.0)
    # (b): both models' attention distance, independent above, Hungarian below (as (a)), one colour bar
    gb = gs[0, 1].subgridspec(2, 1, hspace=0.32)
    hax = [fig.add_subplot(gb[q, 0]) for q in (0, 1)]
    vmax = 95
    for j, m in enumerate(runs):
        ax = hax[j]
        M = np.array([dist_now(S, m, t) for t in ts])                        # t x layer, between current positions
        im = ax.imshow(M, aspect='auto', origin='lower', cmap='Blues_r', vmin=0, vmax=vmax,
                       extent=(0.5, 12.5, -0.5, len(ts) - 0.5))
        ax.set_yticks(range(len(ts))); ax.set_yticklabels([f'{t:g}' for t in ts]); ax.set_xticks(range(1, 13))
        ax.tick_params(axis='x', labelsize=4.6, pad=1.2, labelbottom=(j == 1)); ax.tick_params(axis='y', labelsize=4.6, pad=1)
        ax.set_ylabel('t', labelpad=1, fontsize=6)
        if j == 1:
            ax.set_xlabel('layer', fontsize=6)
        ax.text(0.0, 1.03, NAMES[m].replace(' pairing (final model)', '').replace(' pairing', ''), transform=ax.transAxes, ha='left',
                va='bottom', fontsize=5.2, color=SUB)
        for (ti, L), v in np.ndenumerate(M):                                # every layer
            ax.text(L + 1, ti, f'{v:.0f}', ha='center', va='center', fontsize=3.5, color='white' if v < 50 else HEAD)
    b0, b1 = hax[0].get_position(), hax[1].get_position()
    cax = fig.add_axes([b0.x1 + 0.005, b1.y0, 0.006, b0.y1 - b1.y0])
    cb = fig.colorbar(im, cax=cax); cb.ax.tick_params(labelsize=4.6, length=1.5, pad=1)
    cax.set_title('mm', fontsize=5, color=SUB, pad=2)
    axs = [None, None, fig.add_subplot(gs[0, 2])]
    ax = axs[2]
    p2 = ax.get_position(); ax.set_position([p2.x0 + 0.03, p2.y0, p2.width - 0.03, p2.height])   # clear of the colour bar
    bins = np.array(R['bins_mm']); xb = np.r_[(bins[:-1] + bins[1:]) / 2, bins[-1] + 15]
    for m in runs:
        for t, ls, lw in ((0.9, '-', 1.2), (0.5, (0, (3, 1.5)), 0.9)):
            arr = np.array([[np.nan if v is None else v for v in s_['sens'][m][str(t)]] for s_ in S], float)
            ax.plot(xb, np.nanmean(arr, 0), color=col[m], lw=lw, ls=ls, marker='o' if t == 0.9 else None, ms=2.2, mec='white', mew=0.4)
    ax.set_yscale('log'); ax.set_ylim(0.35, 90)                           # room above the curves for the legend
    ax.set_xlabel('distance to the moved region (mm)', fontsize=6); ax.set_ylabel('change of velocity (mm)', fontsize=6)
    ax.tick_params(labelsize=5.4)
    leg = [Line2D([], [], color=IND, lw=1.2), Line2D([], [], color=HUN, lw=1.2), Line2D([], [], color=SUB, lw=1.2),
           Line2D([], [], color=SUB, lw=0.9, ls=(0, (3, 1.5)))]
    ax.legend(leg, ['Independent', 'Hungarian', 't = 0.9', 't = 0.5'], frameon=False, fontsize=4.8, loc='upper right', handlelength=1.6, ncol=2,
              columnspacing=0.6)
    ax.grid(axis='y', color=C.LIGHT, lw=0.4, which='both'); ax.set_axisbelow(True)
    # the three panel headers on one line, each at the left of its column
    for q, (lt, title) in enumerate((('(a)', 'Training pairs'), ('(b)', 'Attention distance'), ('(c)', 'Distant region moved'))):
        x0 = gs[0, q].get_position(fig).x0 - (0.03 if q else 0.0)
        fig.text(x0, 0.955, lt, fontsize=7.5, weight='bold', color=HEAD, ha='left', va='bottom')
        fig.text(x0 + 0.032, 0.955, title, fontsize=7, weight='normal', color=HEAD, ha='left', va='bottom')   # headings not bold
    C.save(fig, 'pairing_mechanism_app')


if __name__ == '__main__':
    main()
