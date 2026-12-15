"""Steady-state step time of the two Gaussian trainers of gaussian_splatting_chol (fit.py --trainer splat: every
Gaussian splatted onto the step's pixels; --trainer voxel: each voxel the sum of its K nearest Gaussians, structured-
Voronoi FAISS index) over a grid of Gaussians N x points per step P (TrainConfig / SplatConfig batch_voxels, the same
for both): 1000 steps of one val subject each (PoU, PSF on, the cluster's region / anisotropy priors), ms per step from
the cumulative 'Epoch | Time' prints between steps 250 and 1000 -- after compile, CUDA-graph capture and set-up; KNN
index rebuilds included. One row per (trainer, N, P) -> --out (CSV); restartable (finished rows are skipped).
Figure: scripts/benchmarks/bench_splat_vs_knn_figure.py.

Usage: python scripts/benchmarks/bench_splat_vs_knn.py --data-dir <sa_la_lowmotion400> [--subject <eid>]
         [--ns 256 512 1024 2048 4096 8192] [--ps 512 2048 8192 32768]
         [--out gaussgen/gaussian_splatting_chol/docs/splat_vs_knn_speed.csv] [--work-dir DIR]
"""
import argparse
import csv
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, help="Preprocessed cohort (the val subjects' SAX stacks)")
    ap.add_argument("--subject", default=None, help="Subject ID (default: the first val subject)")
    ap.add_argument("--ns", type=int, nargs="+", default=[256, 512, 1024, 2048, 4096, 8192], help="Gaussians")
    ap.add_argument("--ps", type=int, nargs="+", default=[512, 2048, 8192, 32768], help="Points per step")
    ap.add_argument("--first", type=int, default=250, help="First timed step")
    ap.add_argument("--last", type=int, default=1000, help="Last timed step (and the run length)")
    ap.add_argument("--out", type=Path, default=REPO / "gaussgen/gaussian_splatting_chol/docs/splat_vs_knn_speed.csv")
    ap.add_argument("--work-dir", type=Path, default=None, help="Fit outputs and logs (default: a temporary folder)")
    a = ap.parse_args()
    work = a.work_dir or Path(tempfile.mkdtemp(prefix="splat_vs_knn_"))
    sel = ["--subjects", a.subject] if a.subject else ["--split", "val", "--n-subjects", "1"]
    done = ({(r["trainer"], int(r["n"]), int(r["p"])) for r in csv.DictReader(open(a.out))}
            if a.out.exists() else set())
    for p in a.ps:
        for n in a.ns:
            for tr in ("splat", "voxel"):
                if (tr, n, p) in done:
                    continue
                name = f"{tr}_n{n}_p{p}"
                log = work / "logs" / f"{name}.log"
                log.parent.mkdir(parents=True, exist_ok=True)
                cmd = [sys.executable, "-X", "utf8", "-u", "-m", "gaussgen.gaussian_splatting_chol.implemented.fit",
                       "--data-dir", str(a.data_dir), *sel, "--num-gaussians", str(n), "--render", "pou",
                       "--trainer", tr, "--psf", "on", "--steps", str(a.last + 1), "--holdout", "none",
                       "--region-reg", "1", "--region-margin-mm", "10", "--set", "aniso_reg=0.1",
                       "--set", "max_aniso=8.0", "--set", f"batch_voxels={p}", "--set", "track_every=0",
                       "--print-every", str(a.first), "--eval-every", "100000", "--first-eval-step", "0",
                       "--video-subjects", "0", "--metrics", "psnr", "--wandb", "disabled",
                       "--out-root", str(work / "runs"), "--config-name", f"n{n}_p{p}", "--run-name", name]
                with open(log, "w") as f:
                    rc = subprocess.call(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT)
                text = log.read_text(errors="replace")
                t = {int(e): float(s) for e, s in re.findall(r"Epoch (\d+) \| Time: ([\d.]+)s", text)}
                ok = rc == 0 and a.first in t and a.last in t
                ms = 1000 * (t[a.last] - t[a.first]) / (a.last - a.first) if ok else float("nan")
                fit = re.search(r"(\d+) s of fitting", text)
                row = dict(trainer=tr, n=n, p=p, ms_per_step=f"{ms:.3f}", status="ok" if ok else f"failed rc {rc}",
                           fit_seconds=fit.group(1) if fit else "")
                new = not a.out.exists()
                a.out.parent.mkdir(parents=True, exist_ok=True)
                with open(a.out, "a", newline="") as f:
                    w = csv.DictWriter(f, list(row))
                    if new:
                        w.writeheader()
                    w.writerow(row)
                print(row, flush=True)
    print(f"done: {a.out} (fit logs in {work})")


if __name__ == "__main__":
    main()
