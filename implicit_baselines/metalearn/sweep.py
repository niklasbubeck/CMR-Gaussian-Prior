"""
Grid of meta_train.py runs (architectures, encodings, Reptile settings), each optionally followed by finetune.py.

Usage: python metalearn/sweep.py --grid inner-steps=8,32,128 lr=3e-5,1e-4,3e-4
         [--name sweep] [--run] [--emit FILE] [--finetune "--split val --n-subjects 20 --steps 10000"]
         -- [options for every meta_train.py run, e.g. --n-subjects 100 --epochs 1100 --wandb-tags sweep1]
Grid keys are meta_train.py options without the dashes; for flags, 'true' passes the flag and 'false' omits it
(e.g. save-init=true). Run names: <name>_<key>-<value>_... Without --run the commands are only printed, or written
to --emit (one line per grid point, e.g. for a SLURM array reading line $SLURM_ARRAY_TASK_ID).
Every run takes the same subjects (train_subjects.txt, or the --start-index / --n-subjects passed after --), so the runs
are comparable.
"""
import argparse
import itertools
import os
import shlex
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))       # repository root: implicit_baselines.shared (via common)
import common  # noqa: E402

HERE = Path(__file__).resolve().parent


def quote(cmd: list[str]) -> str:
    return subprocess.list2cmdline(cmd) if os.name == "nt" else shlex.join(cmd)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", nargs="+", required=True, metavar="KEY=V1,V2,...")
    ap.add_argument("--name", default="sweep", help="Run-name prefix. Default: %(default)s")
    ap.add_argument("--run", action="store_true", help="Run the commands one after the other")
    ap.add_argument("--emit", type=Path, default=None, help="Write the commands to this file, one line per run")
    ap.add_argument("--finetune", default=None, metavar="ARGS",
                    help="finetune.py options; if given, finetune.py runs on each run after meta-training")
    args, rest = ap.parse_known_args()
    rest = [a for a in rest if a != "--"]
    out_root = Path(rest[rest.index("--out-root") + 1]) if "--out-root" in rest else common.DEFAULT_OUT_ROOT

    grid = [g.split("=", 1) for g in args.grid]
    keys, values = [k for k, _ in grid], [v.split(",") for _, v in grid]
    jobs = []
    for combo in itertools.product(*values):
        run_name = f"{args.name}_" + "_".join(f"{k}-{v}" for k, v in zip(keys, combo))
        opts = []
        for k, v in zip(keys, combo):
            if v.lower() == "true":
                opts.append(f"--{k}")
            elif v.lower() != "false":
                opts += [f"--{k}", v]
        cmds = [[sys.executable, str(HERE / "meta_train.py"), *rest, "--run-name", run_name, *opts]]
        if args.finetune is not None:
            cmds.append([sys.executable, str(HERE / "finetune.py"), "--train-run", str(out_root / run_name),
                         *shlex.split(args.finetune)])
        jobs.append(cmds)

    lines = [" && ".join(quote(c) for c in cmds) for cmds in jobs]
    if args.emit:
        args.emit.write_text("\n".join(lines) + "\n")
        print(f"{len(lines)} runs written to {args.emit}")
    if not args.run:
        if not args.emit:
            print("\n".join(lines))
        return
    for i, cmds in enumerate(jobs, 1):
        for cmd in cmds:
            print(f"[{i}/{len(jobs)}] {quote(cmd)}", flush=True)
            if subprocess.run(cmd).returncode != 0:
                print(f"[{i}/{len(jobs)}] failed, continuing with the next run")
                break


if __name__ == "__main__":
    main()
