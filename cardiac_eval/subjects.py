"""
Which subjects a run uses, and the record of it.

The preprocessed directory holds the subject splits as text files, one subject ID per line (blank lines and '#'
comments ignored): train_subjects.txt, val_subjects.txt and test_subjects.txt. They must be pairwise disjoint; a
subject folder must hold SAX.nii.gz, SAX_region.nii.gz and SAX_centre.json to be loaded. Each list is used in
ascending ID order (UK Biobank IDs are application-specific pseudonyms, so this order carries no anatomy), and a run
takes a contiguous range of it: --start-index i --n-subjects n -> split[i:i + n], exactly n subjects (an error if the
range runs past the end; without --n-subjects the rest of the list from i).

  training scripts (metalearn/meta_train.py)   the range of train_subjects.txt; metalearn's
                         validation during training (--val-start-index / --val-n-subjects) a range of val_subjects.txt
  fine-tuning scripts    --split val (default) or test: a range of that list as stored by the training run
  single_subject         a cohort fitted one subject after another: --split (default val) with --start-index /
                         --n-subjects (default: the whole list), or --subjects ID ... (any subject folders)

subjects.json in the run directory records the selection: the data directory and the fingerprint of its preprocessing
settings, the three split lists as read at the start of the run, and each block (split, start index, count, IDs). A
fine-tuning run resolves its range against the training run's stored lists -- not the files again, so indices keep
their meaning if a list file changes later -- refuses to overlap the training subjects, and writes its own
subjects.json into its output folder. A resumed run reuses its stored selection.
"""
import hashlib
import json
import os
from pathlib import Path

import torch

from . import files, holdout as holdout_lib

MANIFEST = "subjects.json"
PREP_CONFIG = "preprocess_config.json"
SPLITS = ("train", "val", "test")
SUBJECT_FILES = ("SAX.nii.gz", "SAX_region.nii.gz", "SAX_centre.json")
MIN_FORMAT = 9                                        # region masks (<image>_region.nii.gz)
DEFAULT_DATA_DIR = Path(os.environ.get("UKBB_DATA_DIR", Path.home() / "data" / "ukbb_preprocessed"))
FRAMES_HELP = ("Frames to load: ed (end-diastole, frame 0, only), all, or an integer stride k (frames 0, k, 2k, ...; "
               "t keeps the original frame numbers)")


def add_data_args(ap, single: bool = False, val: bool = False) -> None:
    """The data group of a training script: --data-dir, the training range of train_subjects.txt (--start-index,
    --n-subjects; single: the cohort of single-subject fits, --split with --start-index / --n-subjects, or --subjects),
    --frames, --data-device; val: an optional validation range of val_subjects.txt evaluated during training
    (--val-start-index, --val-n-subjects)."""
    g = ap.add_argument_group("data (subjects: the split lists <data-dir>/{train,val,test}_subjects.txt)")
    g.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                   help="Preprocessed directory (format >= 9) with the split lists. Default: %(default)s "
                        "(env UKBB_DATA_DIR)")
    if single:
        g.add_argument("--split", choices=SPLITS, default="val",
                       help="The list of the cohort (<split>_subjects.txt). Default: %(default)s")
        g.add_argument("--start-index", type=int, default=0,
                       help="First subject of the cohort: index into the --split list (ascending ID). "
                            "Default: %(default)s")
        g.add_argument("--n-subjects", type=int, default=None,
                       help="Subjects fitted, one after another: split[start:start + n]. Default: the rest of the "
                            "--split list from --start-index")
        g.add_argument("--subjects", nargs="+", default=None, metavar="ID",
                       help="Subject IDs instead of --split / --start-index / --n-subjects (any subject folders of "
                            "--data-dir)")
    else:
        g.add_argument("--start-index", type=int, default=0,
                       help="First training subject: index into train_subjects.txt (ascending ID). "
                            "Default: %(default)s")
        g.add_argument("--n-subjects", type=int, default=None,
                       help="Training subjects: exactly this many, train[start:start + n], are loaded. Default: the "
                            "rest of train_subjects.txt from --start-index")
    if val:
        g.add_argument("--val-start-index", type=int, default=0,
                       help="First validation subject evaluated during training: index into val_subjects.txt. "
                            "Default: %(default)s")
        g.add_argument("--val-n-subjects", type=int, default=0,
                       help="Validation subjects evaluated during training (0: none). Default: %(default)s")
    g.add_argument("--frames", default="ed", help=f"{FRAMES_HELP}. Default: %(default)s")
    g.add_argument("--la-views", default="2ch,3ch,4ch",
                   help="Long-axis views loaded for evaluation only (never trained on) -- of the evaluated / video "
                        "subjects: any of 2ch, 3ch, 4ch, or none. Default: %(default)s")
    add_device_arg(g)


def add_device_arg(g) -> None:
    g.add_argument("--data-device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu",
                   help="Where the images live: cuda (sampled on the GPU) or cpu (pinned host RAM, batches gathered "
                        "on a background thread). Default: %(default)s")


# ------------------------------------------------------------------------------------------------- the directory

def prep_config(data_dir: Path) -> dict:
    """The preprocessing settings of data_dir (its preprocess_config.json); an error unless it is a preprocessed
    directory of format >= 9 with uint8 images."""
    path = Path(data_dir) / PREP_CONFIG
    if not path.exists():
        raise SystemExit(f"{data_dir} is not a preprocessed directory (no {PREP_CONFIG})")
    cfg = json.loads(path.read_text())
    if cfg.get("version", 0) < MIN_FORMAT:
        raise SystemExit(f"{data_dir}: preprocessing format {cfg.get('version')} < {MIN_FORMAT} (no region masks)")
    if cfg["prep"].get("dtype", "uint8") != "uint8":
        raise SystemExit(f"{data_dir}: images are {cfg['prep']['dtype']}; the loader expects uint8")
    return cfg


def prep_fingerprint(data_dir: Path) -> str:
    """Hash of the preprocessing settings (format and options, not dates or the selection log)."""
    cfg = prep_config(data_dir)
    blob = json.dumps(dict(version=cfg["version"], prep=cfg["prep"]), sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _id_key(s: str):
    return (0, int(s), s) if s.isdigit() else (1, 0, s)


def split_path(data_dir: Path, split: str) -> Path:
    return Path(data_dir) / f"{split}_subjects.txt"


def read_split(data_dir: Path, split: str) -> list[str]:
    """The subject IDs of <data_dir>/<split>_subjects.txt in ascending ID order; an error if the file is missing,
    empty or lists an ID twice."""
    path = split_path(data_dir, split)
    if not path.exists():
        raise SystemExit(f"{data_dir}: no {path.name} (the {split} subjects, one ID per line)")
    ids = [l.split("#", 1)[0].strip() for l in path.read_text().splitlines()]
    ids = [s for s in ids if s]
    if not ids:
        raise SystemExit(f"{path}: no subject IDs")
    if len(set(ids)) != len(ids):
        dup = sorted({s for s in ids if ids.count(s) > 1}, key=_id_key)
        raise SystemExit(f"{path}: {len(dup)} IDs listed more than once (e.g. {', '.join(dup[:5])})")
    return sorted(ids, key=_id_key)


def read_splits(data_dir: Path) -> dict[str, list[str]]:
    """All three split lists of data_dir; an error unless they are pairwise disjoint."""
    sp = {s: read_split(data_dir, s) for s in SPLITS}
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            _disjoint(dict(subjects=sp[a]), dict(subjects=sp[b]), f"{a}_subjects.txt and {b}_subjects.txt")
    return sp


def is_subject(data_dir: Path, sid: str) -> bool:
    return all((Path(data_dir) / sid / f).exists() for f in SUBJECT_FILES)


def require_present(data_dir: Path, ids: list[str], what: str) -> None:
    missing = [s for s in ids if not is_subject(data_dir, s)]
    if missing:
        raise SystemExit(f"{data_dir}: {len(missing)} of the {what} lack {', '.join(SUBJECT_FILES)} "
                         f"(e.g. {', '.join(missing[:5])})")


def _list_sha(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()[:16]


def block(ids: list[str], start: int, n: int | None, what: str, split: str | None = None) -> dict:
    """ids[start:start + n], exactly n of them (n None: the rest of the list from start)."""
    if n is None:
        n = len(ids) - start
    if n < 1:
        raise SystemExit(f"{what}: need at least one subject (got {n})")
    if start < 0 or start + n > len(ids):
        raise SystemExit(f"{what}: subjects {start} .. {start + n - 1} requested, the "
                         f"{f'{split} list' if split else 'list'} holds {len(ids)} (0 .. {len(ids) - 1})")
    return dict(split=split, start_index=start, n_subjects=n, subjects=ids[start:start + n])


def _disjoint(a: dict, b: dict, names: str) -> None:
    both = sorted(set(a["subjects"]) & set(b["subjects"]), key=_id_key)
    if both:
        raise SystemExit(f"{names} overlap in {len(both)} subjects (e.g. {', '.join(both[:5])})")


def _splits_record(data_dir: Path, sp: dict[str, list[str]]) -> dict:
    return {s: dict(file=split_path(data_dir, s).name, n=len(ids), sha=_list_sha(ids), subjects=ids)
            for s, ids in sp.items()}


# --------------------------------------------------------------------------------------------- training runs

def train_block(args) -> dict:
    """The training range of a multi-subject script: --start-index / --n-subjects of train_subjects.txt (the subjects
    must be present). Sets args.n_subjects when it was None."""
    b = block(read_split(args.data_dir, "train"), args.start_index, args.n_subjects, "--start-index / --n-subjects",
              "train")
    require_present(args.data_dir, b["subjects"], "selected training subjects")
    args.n_subjects = b["n_subjects"]
    return b


def cohort_block(args) -> dict:
    """single_subject: the cohort, fitted one subject after another -- --subjects ID ... (any subject folders; split
    and start index None), else --start-index / --n-subjects of the --split list. Sets args.n_subjects."""
    if args.subjects:
        ids = list(dict.fromkeys(args.subjects))                   # unique, in the given order
        b = dict(split=None, start_index=None, n_subjects=len(ids), subjects=ids)
    else:
        b = block(read_split(args.data_dir, args.split), args.start_index, args.n_subjects,
                  "--start-index / --n-subjects", args.split)
    require_present(args.data_dir, b["subjects"], "selected subjects")
    args.n_subjects = b["n_subjects"]
    return b


def run_selection(args, run_dir: Path, resume: bool, val: bool = False, single: bool = False) -> dict:
    """The subjects of a training run: on a fresh run the train block (--start-index, --n-subjects of
    train_subjects.txt; single: the cohort of cohort_block) and, with val, the validation block (--val-start-index,
    --val-n-subjects of val_subjects.txt; none when 0), written to <run_dir>/subjects.json with the three lists; on
    resume the stored selection, which the arguments must match (single: the stored settings select it)."""
    path = Path(run_dir) / MANIFEST
    sha = prep_fingerprint(args.data_dir)
    if resume and path.exists():
        m = json.loads(path.read_text())
        want = [] if single else [("train", args.start_index, args.n_subjects)]
        if val:
            want.append(("val", args.val_start_index, args.val_n_subjects))
        for name, start, n in want:
            have = m.get(name) or dict(start_index=start, n_subjects=0)
            if n and (have["start_index"], have["n_subjects"]) != (start, n):
                raise SystemExit(f"{path}: the run's {name} subjects are {have['start_index']} + {have['n_subjects']}, "
                                 f"the arguments ask for {start} + {n}")
        if m["prep_sha"] != sha:
            raise SystemExit(f"{args.data_dir}: preprocessing settings differ from the run's ({path})")
        args.n_subjects = m["train"]["n_subjects"]
        return m
    sp = read_splits(args.data_dir)
    train = cohort_block(args) if single else train_block(args)
    m = dict(data_dir=str(Path(args.data_dir).resolve()), prep_sha=sha, order="ascending subject ID",
             splits=_splits_record(args.data_dir, sp), train=train)
    if val and args.val_n_subjects > 0:
        m["val"] = block(sp["val"], args.val_start_index, args.val_n_subjects, "--val-start-index / --val-n-subjects",
                         "val")
        require_present(args.data_dir, m["val"]["subjects"], "selected validation subjects")
        _disjoint(m["train"], m["val"], "the training and validation subjects")
    files.write_json(m, path)
    return m


# ----------------------------------------------------------------------------------------- fine-tuning runs

def add_finetune_subject_args(g) -> None:
    g.add_argument("--split", choices=("val", "test"), default="val",
                   help="The subjects to fit: a range of the training run's stored val or test list (subjects.json). "
                        "Default: %(default)s")
    g.add_argument("--start-index", type=int, default=0,
                   help="First subject: index into the --split list (ascending ID). Default: %(default)s")
    g.add_argument("--n-subjects", type=int, default=None,
                   help="Subjects to fit: exactly this many are loaded. Default: the rest of the --split list from "
                        "--start-index")


def finetune_out_name(args) -> str:
    """The fine-tuning run's folder in the training run: --name, else
    finetune_<split>_s<start-index>_n<n-subjects>_ho-<holdout>, the --holdout protocol in its canonical spelling
    (cardiac_eval.holdout: ho-none, ho-every2, ho-stride3, ...), so fits with different hold-outs get their own
    folders."""
    if args.name:
        return args.name
    hold = holdout_lib.Holdout(getattr(args, "holdout_every", 0))
    return f"finetune_{args.split}_s{args.start_index}_n{args.n_subjects}_ho-{hold.spec}"


def finetune_selection(args, train_run: Path) -> tuple[Path, Path, dict]:
    """The subjects of a fine-tuning run of train_run: --start-index / --n-subjects of the training run's stored
    --split list (val or test), disjoint from its training subjects, present in the data directory (--data-dir,
    default the training run's), whose preprocessing must match. Sets args.n_subjects when it was None and writes
    <out>/subjects.json, out = <train_run>/<finetune_out_name> (an error if out already holds other subjects).
    Returns (out, data directory, manifest)."""
    tm = json.loads((Path(train_run) / MANIFEST).read_text())
    if "splits" not in tm:
        raise SystemExit(f"{train_run}: its {MANIFEST} has no split lists (a run from before the "
                         f"{{train,val,test}}_subjects.txt files); retrain it")
    data_dir = Path(args.data_dir or tm["data_dir"])
    if prep_fingerprint(data_dir) != tm["prep_sha"]:
        raise SystemExit(f"{data_dir}: preprocessing settings differ from the training run's ({train_run})")
    ev = block(tm["splits"][args.split]["subjects"], args.start_index, args.n_subjects,
               "--start-index / --n-subjects", args.split)
    args.n_subjects = ev["n_subjects"]
    _disjoint(tm["train"], ev, "the fine-tuning subjects and the training run's training subjects")
    require_present(data_dir, ev["subjects"], "selected subjects")
    m = dict(train_run=str(Path(train_run).resolve()), data_dir=str(data_dir.resolve()), prep_sha=tm["prep_sha"],
             order=tm["order"], split_sha=tm["splits"][args.split]["sha"],
             train=dict(start_index=tm["train"]["start_index"], n_subjects=tm["train"]["n_subjects"]), eval=ev)
    out = Path(train_run) / finetune_out_name(args)
    path = out / MANIFEST
    if path.exists():
        old = json.loads(path.read_text())
        if old["eval"]["subjects"] != ev["subjects"]:
            raise SystemExit(f"{out} holds a fine-tuning run of other subjects ({path}); use another --name")
    out.mkdir(parents=True, exist_ok=True)
    files.write_json(m, path)
    return out, data_dir, m
