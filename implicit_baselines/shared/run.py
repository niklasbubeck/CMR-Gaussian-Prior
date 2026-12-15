"""
A training run (metalearn/meta_train.py, feat_grid_cohort/train.py, shared/per_subject.py): the
argument groups the scripts share (paths, the epoch schedule), argument parsing that remembers what was given on the
command line (resuming), the start or resumption of a run directory and the power-of-2 epoch checkpoints.

Layout: a run lives in <out-root>/compr_<c>/<run-name>/, out-root by default <results root>/<pipeline> (the results
root UKBB_OUT_ROOT or ~/Documents/results/Gauss_prior), c the network's parameter count as a percentage of a typical
subject's voxels (--param-fraction x 100, e.g. compr_10; with an explicit --width or --params the realised
percentage; --compr-label C: compr_<C>, shared/sizing.py), and run-name by default the start time YY.MM.DD-HH.MM.SS.mmm, plus _<--name-suffix> if given. --resume / finetune.py --train-run find a
run by its name under any compr_* folder (or by its path).

Subject-specific results (a single-subject run's checkpoints and logs; every run's videos, stills, NIfTI predictions,
previews and fitted codes / weights) go to sub-folders named after the subject ID; what concerns the run as a whole
(config, subjects, shared checkpoints, aggregate logs and learning curves) stays at its top.

Conventions: the run directory holds config.json (all settings), subjects.json (the subjects, shared/subjects.py),
checkpoints (the epoch pipelines: epoch_<n>.pt at --first-save-epoch x 2^k up to --last-save-epoch, plus 0 with
--save-init; feat_grid_cohort and the per-subject loop: their own step schedules), checkpoints/last.pt (the full state, for
--resume) and DONE when finished. --resume continues from last.pt with the stored settings; options given on the
command line override them (e.g. a larger --epochs).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

from . import files, runtime


def results_root() -> Path:
    return Path(os.environ.get("UKBB_OUT_ROOT", Path.home() / "Documents" / "results" / "Gauss_prior"))


def add_path_args(ap, out_root: Path) -> None:
    g = ap.add_argument_group("paths")
    g.add_argument("--out-root", type=Path, default=out_root,
                   help="Pipeline results folder; runs go to <out-root>/compr_<c>/<run-name>. Default: %(default)s")
    g.add_argument("--run-name", default=None,
                   help="Run folder name. Default: the start time, YY.MM.DD-HH.MM.SS.mmm")
    g.add_argument("--name-suffix", default=None,
                   help="Appended to the run folder name: <run-name or start time>_<suffix> (e.g. omega30). With "
                        "--resume, pass the whole folder name as --run-name instead")
    g.add_argument("--resume", action="store_true",
                   help="Continue the run --run-name (found under any compr_* folder of --out-root, or a path) from "
                        "checkpoints/last.pt with its stored settings and subjects; options given on the command line "
                        "override the settings (e.g. a larger --epochs)")


def timestamp() -> str:
    """The current local time as YY.MM.DD-HH.MM.SS.mmm."""
    t = time.time()
    return time.strftime("%y.%m.%d-%H.%M.%S", time.localtime(t)) + f".{int(t * 1000) % 1000:03d}"


def compression_label(size: dict) -> str:
    """compr_<c>: --compr-label if given, else --param-fraction in percent, or with an explicit --width / --params the
    realised percentage."""
    if size.get("compr_label"):
        return f"compr_{size['compr_label']:g}"
    pct = 100 * (size["param_fraction"] if size["width_from"] == "--param-fraction" else size["params_over_voxels"])
    return f"compr_{pct:.3g}"


def new_run_dir(out_root: Path, size: dict, run_name: str | None, suffix: str | None = None) -> Path:
    """<out-root>/compr_<c>/<run-name or the start time>[_<suffix>]. A start-time folder is created here, atomically:
    runs started in the same millisecond (a parallel queue) retry with the next timestamp instead of sharing it."""
    if suffix and (any(c in suffix for c in '/\:*?"<>|') or suffix.strip(". ") != suffix):
        raise SystemExit(f"--name-suffix {suffix!r}: not usable in a folder name")
    parent = Path(out_root) / compression_label(size)
    if run_name:
        return parent / (f"{run_name}_{suffix}" if suffix else run_name)
    parent.mkdir(parents=True, exist_ok=True)
    for _ in range(1000):
        d = parent / (f"{timestamp()}_{suffix}" if suffix else timestamp())
        try:
            d.mkdir()
            return d
        except FileExistsError:
            time.sleep(0.003)
    raise SystemExit(f"could not create a unique run folder in {parent}")


def find_run(out_root: Path, run_name: str | None) -> Path | None:
    """The existing run named run_name: a path, <out-root>/<run_name>, or <out-root>/compr_*/<run_name> (unique);
    None if there is none."""
    if not run_name:
        raise SystemExit("--resume needs --run-name")
    for p in (Path(run_name), Path(out_root) / run_name):
        if (p / "config.json").exists():
            return p
    hits = [p for p in Path(out_root).glob(f"compr_*/{run_name}") if (p / "config.json").exists()]
    if len(hits) > 1:
        raise SystemExit(f"--run-name {run_name} matches several runs: {', '.join(map(str, hits))}; pass its path")
    return hits[0] if hits else None


def locate_run(path: Path) -> Path:
    """A training run given by its path, or by <out-root>/<run-name> when it lives in a compr_* folder."""
    path = Path(path)
    if (path / "config.json").exists():
        return path
    hit = find_run(path.parent, path.name)
    if hit is None:
        raise SystemExit(f"no training run {path} (nor {path.parent / 'compr_*' / path.name})")
    return hit


def add_epoch_args(ap, init_help: str) -> None:
    """The epoch schedule of the epoch-based multi-subject pipelines (metalearn): --epochs (1100),
    checkpoints at --first-save-epoch x 2^k up to --last-save-epoch (2, 4, ..., 1024) plus 0 with --save-init, last.pt
    every --resume-every epochs."""
    g = ap.add_argument_group("epochs and checkpoints")
    g.add_argument("--epochs", type=int, default=1100,
                   help="Epochs (passes over the training subjects); at least the last checkpoint epoch. "
                        "Default: %(default)s")
    g.add_argument("--first-save-epoch", type=int, default=2,
                   help="First checkpoint epoch; later ones double it. Default: %(default)s")
    g.add_argument("--last-save-epoch", type=int, default=1024,
                   help="Last checkpoint epoch: the largest first x 2^k <= this. Default: %(default)s")
    g.add_argument("--save-init", type=runtime.str2bool, default=True, metavar="BOOL",
                   help=f"Also checkpoint epoch 0 ({init_help}). Default: %(default)s")
    g.add_argument("--resume-every", type=int, default=10,
                   help="Write checkpoints/last.pt (full state for --resume) every n epochs. Default: %(default)s")


def parse_args(ap: argparse.ArgumentParser) -> tuple[argparse.Namespace, set[str]]:
    """The arguments and the names of those given explicitly on the command line (they override stored settings on
    --resume). The parser should be built with allow_abbrev=False."""
    args = ap.parse_args()
    argv = sys.argv[1:]
    explicit = {a.dest for a in ap._actions for o in a.option_strings
                if any(x == o or x.startswith(o + "=") for x in argv)}
    return args, explicit


def checkpoint_epochs(args) -> list[int]:
    """The checkpoint epochs of add_epoch_args: --first-save-epoch x 2^k <= --last-save-epoch (--epochs must reach
    the last). Call after start(), which restores a resumed run's settings."""
    first, last = args.first_save_epoch, args.last_save_epoch
    if first < 1 or last < first:
        raise SystemExit(f"need 1 <= --first-save-epoch ({first}) <= --last-save-epoch ({last})")
    out = [first]
    while out[-1] * 2 <= last:
        out.append(out[-1] * 2)
    if args.epochs < out[-1]:
        raise SystemExit(f"--epochs ({args.epochs}) must reach the last checkpoint epoch ({out[-1]})")
    return out


def start(args, explicit: set[str], path_args: tuple[str, ...], run_dir: Path,
          ckpt_subdir: str | Path | None = "checkpoints"):
    """Start or resume the run in run_dir (new_run_dir / find_run), its checkpoints in run_dir / ckpt_subdir; None:
    no run-level checkpoints (per-subject runs: each subject's in <subject>/checkpoints, resumed by the script).
    Resuming (--resume and a last.pt; without ckpt_subdir: a config.json): the stored config.json settings replace
    those not given on the command line (path_args are turned back into Paths). A fresh run refuses a directory that
    already has checkpoints. Creates the checkpoint folder and removes a DONE marker. Returns (run_dir, ckpt_dir or
    None, the last.pt checkpoint or None, the stored config or None)."""
    run_dir = Path(run_dir)
    args.run_name = run_dir.name
    ckpt_dir = run_dir / ckpt_subdir if ckpt_subdir is not None else None
    marker = ckpt_dir / "last.pt" if ckpt_dir else run_dir / "config.json"
    resume = stored = None
    if args.resume and marker.exists():
        stored = json.loads((run_dir / "config.json").read_text())
        changed = sorted(k for k in explicit - {"resume"}
                         if k in stored and stored[k] != files.jsonable(getattr(args, k)))
        for k, v in stored.items():
            if hasattr(args, k) and k not in explicit:
                setattr(args, k, Path(v) if k in path_args and v else v)
        resume = files.load_ckpt(marker) if ckpt_dir else None
        at = f" at epoch {resume['epoch']}, step {resume.get('step')}" if resume else ""
        print(f"resuming {run_dir}{at}" + (f"; overridden on the command line: {', '.join(changed)}" if changed else ""))
    elif args.resume:
        print(f"no {marker}: starting {run_dir} from scratch")
    elif any(ckpt_dir.glob("*.pt")) if ckpt_dir else any(run_dir.glob("*/checkpoints/*.pt")):
        raise SystemExit(f"{run_dir} already has checkpoints: pass --resume to continue it, or another --run-name")
    (ckpt_dir or run_dir).mkdir(parents=True, exist_ok=True)
    (run_dir / "DONE").unlink(missing_ok=True)
    return run_dir, ckpt_dir, resume, stored
