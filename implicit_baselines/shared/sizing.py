"""
Default network size of every pipeline (single_subject/, metalearn/): a parameter budget of
--param-fraction (10 %) of a typical subject's voxel count -- the voxels a network is fitted to: sampling-region pixels
per SAX slice x slices x loaded frames -- with the width solved for at fixed --depth. --params N gives the budget
directly instead (e.g. 2560 / 10240 / 40960 to match 256 / 1024 / 4096 Gaussians of 10 parameters); the realised
parameters / voxels then name the compr_<c> folder and set the recipe's learning rate. An explicit --width overrides
both. --compr-label C names the folder compr_<C> instead (a nominal compression, e.g. 3 / 12 / 50 for those budgets,
whose realised percentages depend on the cohort); it changes nothing else.

  pixels per slice   the mean sampling-region pixel count of the SAX slices of the cohort
  slices             --size-slices if given, else the median slice count of the cohort (stacks hold 7-12 slices); for
                     single_subject without --size-cohort, 10
  frames             the frames loaded (--frames: all 50, ed 1, a stride k 50 / k), median over the cohort

The cohort (only its SAX headers and region masks are read): the training subjects of metalearn;
for single_subject the --size-cohort range of train_subjects.txt (e.g. the training range of the multi-subject run it
is compared with), else its first DEFAULT_COHORT (100) subjects. With the same cohort, frames and model options all pipelines get the same
width, and a single-subject run starts from exactly a metalearn epoch-0 network.

The budget counts the coordinate MLP in -> width (depth times) -> 1: in*w + w + (depth - 1)(w^2 + w) + w + 1. The positive root for the budget is rounded to the nearest integer, so the realised
fraction stays within about 1 % of --param-fraction.
"""
import math
import statistics
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np

from cardiac_eval.sax import frame_slice

DEFAULT_FRACTION = 0.10
DEFAULT_SLICES = 10
DEFAULT_COHORT = 100                                  # single_subject without --size-cohort


def add_size_args(g, cohort_arg: bool = False) -> None:
    g.add_argument("--param-fraction", type=float, default=DEFAULT_FRACTION,
                   help="Without --width: the network's parameter count as a fraction of a typical subject's voxels "
                        "(region pixels per slice x slices x loaded frames; shared/sizing.py); also names the results "
                        "folder compr_<100 x fraction>. Default: %(default)s")
    g.add_argument("--params", type=int, default=None, metavar="N",
                   help="Without --width: the parameter budget N given directly, instead of --param-fraction (e.g. "
                        "2560 = 256 Gaussians x 10 parameters); the results folder is then compr_<realised parameters "
                        "/ typical voxels in %%>. Default: from --param-fraction")
    g.add_argument("--compr-label", type=positive_label, default=None, metavar="C",
                   help="Name the results folder compr_<C> (a nominal compression in %%, e.g. --params 2560 "
                        "--compr-label 3) instead of the compression of the size options; only the name changes. "
                        "Default: none")
    g.add_argument("--size-slices", type=int, default=None,
                   help="Slices of the typical subject for --param-fraction. Default: the median slice count of the "
                        f"cohort{'' if not cohort_arg else ' (--size-cohort)'}, else {DEFAULT_SLICES}")
    if cohort_arg:
        g.add_argument("--size-cohort", type=int, nargs=2, default=None, metavar=("START", "N"),
                       help="The cohort of the typical subject: subjects START .. START+N-1 of train_subjects.txt "
                            "(e.g. the training range of a multi-subject run, for the same width). Default: its first "
                            f"{DEFAULT_COHORT} subjects for the pixels per slice, with {DEFAULT_SLICES} slices")


def positive_label(s: str) -> float:
    """argparse type of --compr-label: a positive number."""
    try:
        v = float(s)
    except ValueError:
        v = -1.0
    if not (v > 0 and math.isfinite(v)):
        import argparse
        raise argparse.ArgumentTypeError(f"--compr-label {s!r}: a positive number (the compression in %)")
    return v


def cohort_stats_from_files(data_dir: Path, ids: list[str], frames: str, workers: int = 8) -> dict:
    """Mean region pixels per SAX slice, median slices and median loaded frames of the subjects ids, reading only the
    SAX headers and region masks."""
    def one(sid):
        d = Path(data_dir) / sid
        T = int(nib.load(str(d / "SAX.nii.gz")).shape[3])
        m = np.asanyarray(nib.load(str(d / "SAX_region.nii.gz")).dataobj)
        m = m.reshape(m.shape[:3]) > 0
        return int(m.sum()), m.shape[2], len(range(*frame_slice(frames, T).indices(T)))
    with ThreadPoolExecutor(max(1, workers)) as ex:
        r = list(ex.map(one, ids))
    return dict(px_per_slice=sum(a for a, _, _ in r) / sum(s for _, s, _ in r),
                median_slices=float(statistics.median(s for _, s, _ in r)),
                frames=float(statistics.median(f for _, _, f in r)), n_subjects=len(ids))


def mlp_params(in_dim: int, width: int, depth: int) -> int:
    """Parameters of in_dim -> width (depth hidden layers) -> 1."""
    return in_dim * width + width + (depth - 1) * (width * width + width) + width + 1


def solve_width(budget: float, in_dim: int, depth: int) -> int:
    a, b, c = depth - 1, in_dim + depth + 1, 1 - budget
    w = -c / b if a == 0 else (-b + math.sqrt(b * b - 4 * a * c)) / (2 * a)
    return max(1, round(w))


def budget_of(args, voxels: float) -> tuple[float, str]:
    """The parameter budget and its source: --params N, else --param-fraction x the typical subject's voxels."""
    n = getattr(args, "params", None)
    if n:
        if n < 1:
            raise SystemExit(f"--params {n}: must be >= 1")
        return float(n), "--params"
    return args.param_fraction * voxels, "--param-fraction"


def resolve(args, stats: dict, in_dim: int, slices_from_cohort: bool, fixed: int = 0) -> dict:
    """The parameter budget of the arguments and cohort statistics; sets args.width when it is None. Returns the record
    stored in config.json ('size'; param_fraction: the budget / voxels). fixed: parameters outside the MLP that count
    toward the budget (a per-subject code; in_dim then includes the code's input columns)."""
    slices = (args.size_slices if args.size_slices is not None
              else stats["median_slices"] if slices_from_cohort else DEFAULT_SLICES)
    voxels = stats["px_per_slice"] * slices * stats["frames"]
    budget, source = budget_of(args, voxels)
    auto = args.width is None
    if auto:
        args.width = solve_width(budget - fixed, in_dim, args.depth)
    n = mlp_params(in_dim, args.width, args.depth) + fixed
    return dict(width_from=source if auto else "--width", param_fraction=budget / voxels,
                compr_label=getattr(args, "compr_label", None),
                px_per_slice=stats["px_per_slice"], slices=slices,
                slices_from=("--size-slices" if args.size_slices is not None
                             else "cohort median" if slices_from_cohort else "default"),
                frames=stats["frames"], cohort_subjects=stats["n_subjects"], voxels=voxels, budget=budget,
                width=args.width, depth=args.depth, in_dim=in_dim, fixed=fixed, params=n,
                params_over_voxels=n / voxels)


def plan(args, cohort_ids: list[str], in_dim: int, slices_from_cohort: bool = True, fixed: int = 0) -> dict:
    """resolve() for the cohort cohort_ids of args.data_dir at args.frames."""
    return resolve(args, cohort_stats_from_files(args.data_dir, cohort_ids, args.frames, args.workers), in_dim,
                   slices_from_cohort, fixed)


def describe(size: dict) -> str:
    if size["width_from"] == "--width":
        return (f"network size: --width {size['width']} given ({size['params'] / 1e3:.1f} k params, "
                f"{100 * size['params_over_voxels']:.2f} % of {size['voxels'] / 1e6:.2f} M voxels)")
    voxels = (f"{size['px_per_slice']:.0f} px/slice ({size['cohort_subjects']} subjects) x {size['slices']:g} slices "
              f"({size['slices_from']}) x {size['frames']:g} frames")
    head = (f"--params {size['budget']:.0f} given ({100 * size['param_fraction']:.2f} % of {voxels})"
            if size["width_from"] == "--params"
            else f"{100 * size['param_fraction']:g} % of {voxels} = {size['budget'] / 1e3:.1f} k params")
    return (f"network size: {head} -> width {size['width']} at depth {size['depth']} ({size['params']} params, "
            f"{100 * size['params_over_voxels']:.2f} %)")
