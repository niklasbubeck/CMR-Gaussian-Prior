"""Figure of scripts/benchmarks/bench_splat_vs_knn.py: splat vs voxel / KNN Gaussian fitting, steady-state step time
over Gaussians N x points per step P -- step time vs N per P, the speed-up map (KNN time / splat time) with the
break-even, step time vs N x P. Usage: python scripts/benchmarks/bench_splat_vs_knn_figure.py
[--csv gaussgen/gaussian_splatting_chol/docs/splat_vs_knn_speed.csv] [--out <csv stem>.png] [--gpu NAME]"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
_ap = argparse.ArgumentParser(description=__doc__)
_ap.add_argument("--csv", type=Path, default=REPO / "gaussgen/gaussian_splatting_chol/docs/splat_vs_knn_speed.csv")
_ap.add_argument("--out", type=Path, default=None, help="Default: the CSV's name with .png")
_ap.add_argument("--gpu", default="RTX 5070 Laptop", help="GPU named in the title. Default: %(default)s")
ARGS = _ap.parse_args()

INK, MUTED, GRIDC, SURF = "#1f1f1e", "#6b6a66", "#e4e3df", "#fcfcfb"
RAMP = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b", "#104281", "#0d366b"]   # one-hue ordinal ramp (blue 250 / 400 / 550 / 700)
COMPR = {256: "3 %", 1024: "12 %", 4096: "50 %"}
GREEN = "#008300"                                         # the break-even (palette green)
BE_LABEL = "break-even: splat and KNN equally fast"

rows = [r for r in csv.DictReader(open(ARGS.csv)) if r["status"] == "ok"]
ms = {(r["trainer"], int(r["n"]), int(r["p"])): float(r["ms_per_step"]) for r in rows}
NS = sorted({k[1] for k in ms})
PS = sorted({k[2] for k in ms})
P_COL = {p: RAMP[i % len(RAMP)] for i, p in enumerate(PS)}  # one-hue ordinal ramp


def crossing(p):
    """(N*, ms*) where the splat and KNN step times cross at P = p (log-log interpolation), or None."""
    ns = [n for n in NS if ("splat", n, p) in ms and ("voxel", n, p) in ms]
    for a, b in zip(ns, ns[1:]):
        ra = np.log(ms[("voxel", a, p)] / ms[("splat", a, p)])
        rb = np.log(ms[("voxel", b, p)] / ms[("splat", b, p)])
        if ra > 0 >= rb:
            f = ra / (ra - rb)                           # fraction of the way from a to b (in log N)
            n = np.exp(np.log(a) + f * (np.log(b) - np.log(a)))
            t = np.exp(np.log(ms[("splat", a, p)]) + f * (np.log(ms[("splat", b, p)]) - np.log(ms[("splat", a, p)])))
            return n, t
    return None


CROSS = {p: crossing(p) for p in PS}
CROSS = {p: c for p, c in CROSS.items() if c is not None}

plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "text.color": INK})
fig, axes = plt.subplots(1, 3, figsize=(19, 5.8), constrained_layout=True)
fig.patch.set_facecolor(SURF)

# 1: ms / step vs N
ax = axes[0]
for p in PS:
    for tr, ls, lab in (("splat", "-", "splat"), ("voxel", "--", "voxel / KNN")):
        x = [n for n in NS if (tr, n, p) in ms]
        y = [ms[(tr, n, p)] for n in x]
        if x:
            ax.plot(x, y, ls, color=P_COL[p], lw=2, marker="o", ms=4, label=f"{lab}, {p} points / step")
if CROSS:
    ax.plot([c[0] for c in CROSS.values()], [c[1] for c in CROSS.values()], "-", color=GREEN, lw=1.5,
            zorder=5, label=f"{BE_LABEL} (where each pair of lines crosses)")
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xticks(NS, [f"{n}" + (f"\n({COMPR[n]})" if n in COMPR else "") for n in NS])
ax.set_xlabel("Gaussians N (compression)")
ax.set_ylabel("ms per optimisation step")
ax.set_title("Step time vs Gaussians", loc="left", fontsize=11)
ax.legend(fontsize=8, frameon=False, handlelength=3.5)

# 2: speed-up heatmap (KNN time / splat time)
ax = axes[1]
S = np.full((len(PS), len(NS)), np.nan)
for i, p in enumerate(PS):
    for j, n in enumerate(NS):
        if ("splat", n, p) in ms and ("voxel", n, p) in ms:
            S[i, j] = ms[("voxel", n, p)] / ms[("splat", n, p)]
cmap = LinearSegmentedColormap.from_list("div", ["#d95926", "#f1d3c4", "#efeeea", "#c6dbf3", "#2a78d6"])
L = np.log2(S)
lim = np.nanmax(np.abs(L)) if np.isfinite(L).any() else 1
im = ax.imshow(L, cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), origin="lower", aspect="auto")
for i in range(len(PS)):
    for j in range(len(NS)):
        if np.isfinite(S[i, j]):
            ax.text(j, i, f"{S[i, j]:.1f}x", ha="center", va="center", fontsize=10, color=INK)
# break-even on continuous axes: column j <-> N = NS[0] * 2^j, so N* sits at x = log2(N* / NS[0]); one point per row
# (the interpolated crossing at that P), joined row centre to row centre
pts = [(np.log2(CROSS[p][0] / NS[0]), i) for i, p in enumerate(PS) if p in CROSS]
if len(pts) >= 2:
    xs, ys = [q[0] for q in pts], [q[1] for q in pts]
    ax.plot(xs, ys, color=GREEN, lw=1.5, zorder=5)            # from the first row's centre to the last row's
    ax.set_xlim(-0.5, len(NS) - 0.5)
    ax.set_ylim(-0.5, len(PS) - 0.5)
ax.set_xticks(range(len(NS)), [f"{n}" + (f"\n({COMPR[n]})" if n in COMPR else "") for n in NS])
ax.set_yticks(range(len(PS)), [str(p) for p in PS])
ax.set_xlabel("Gaussians N (compression)")
ax.set_ylabel("points per step P")
ax.set_title("Speed-up of splat over voxel / KNN (KNN time / splat time)\nblue: splat faster, orange: KNN faster", loc="left",
             fontsize=11)
from matplotlib.lines import Line2D  # noqa: E402
ax.legend([Line2D([], [], color=GREEN, lw=1.5)],
          [f"{BE_LABEL}\n(interpolated crossing per row; axes continuous, log-spaced)"],
          loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False, fontsize=9, handlelength=3)
cb = fig.colorbar(im, ax=ax, fraction=0.05)
ticks = [t for t in (-4, -3, -2, -1, 0, 1, 2, 3, 4) if abs(t) <= lim + 1e-9]
cb.set_ticks(ticks, labels=[f"{2.0 ** t:g}x" for t in ticks])
cb.outline.set_visible(False)

# 3: ms / step vs N x P
ax = axes[2]
for tr, mk, lab in (("splat", "o", "splat"), ("voxel", "s", "voxel / KNN")):
    for p in PS:
        x = [n * p for n in NS if (tr, n, p) in ms]
        y = [ms[(tr, n, p)] for n in NS if (tr, n, p) in ms]
        ax.plot(x, y, "-" if tr == "splat" else "--", color=P_COL[p], lw=1.5, marker=mk, ms=5,
                label=f"{lab}, {p} points / step")
if CROSS:
    ax.plot([c[0] * p for p, c in CROSS.items()], [c[1] for c in CROSS.values()], "-", color=GREEN, lw=1.5,
            zorder=5, label=f"{BE_LABEL} (where each pair of lines crosses)")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Gaussians x points per step (N x P)")
ax.set_ylabel("ms per optimisation step")
ax.set_title("Step time vs the splat workload N x P", loc="left", fontsize=11)
ax.legend(fontsize=8, frameon=False, handlelength=3.5)

for a in (axes[0], axes[2]):
    a.set_facecolor(SURF)
    a.grid(True, color=GRIDC, lw=0.8, which="major")
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
fig.suptitle("Gaussian fitting speed, splat vs voxel / KNN (structured-Voronoi FAISS): steady-state ms per step "
             f"(steps 250-1000, after compile / CUDA-graph capture), 1 subject, PoU, PSF on, {ARGS.gpu}",
             fontsize=11, x=0.01, ha="left")
out = ARGS.out or ARGS.csv.with_suffix(".png")
fig.savefig(out, dpi=130, bbox_inches="tight", facecolor=SURF)
print(out)
