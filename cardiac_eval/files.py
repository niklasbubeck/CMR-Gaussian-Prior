"""Files of a run (every method of the repository): JSON (configs, splits), atomic checkpoints, the epoch_<n>.pt /
step_<n>.pt listing and append-only CSV logs."""
import atexit
import csv
import json
import os
import re
import time
import warnings
from pathlib import Path

import torch


def jsonable(obj):
    """Configs (dicts with Paths, numpy scalars / arrays, tuples, dataclasses) -> plain JSON values."""
    import numpy as np
    from dataclasses import asdict, is_dataclass
    if is_dataclass(obj) and not isinstance(obj, type):
        return jsonable(asdict(obj))
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def write_json(obj, path: Path) -> None:
    """Atomically (a reader, or another process writing the same file, never sees it half-written)."""
    write_text(Path(path), json.dumps(jsonable(obj), indent=2))


def write_text(path: Path, text: str) -> None:
    """path.write_text via a temporary file of this process, then an atomic rename."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def write_csv(df, path: Path) -> None:
    """DataFrame.to_csv (no index) atomically, as write_text."""
    write_text(Path(path), df.to_csv(index=False))


def atomic_save(obj, path: Path) -> None:
    """torch.save via a temporary file, so a reader never sees a half-written checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_ckpt(path: Path, map_location="cpu") -> dict:
    return torch.load(path, map_location=map_location, weights_only=False)


def checkpoints(ckpt_dir: Path, unit: str = "epoch") -> list[tuple[int, Path]]:
    """[(n, path)] of the <unit>_<n>.pt checkpoints (epoch_<n>.pt, step_<n>.pt), oldest first."""
    out = []
    for p in Path(ckpt_dir).glob(f"{unit}_*.pt"):
        m = re.fullmatch(rf"{unit}_(\d+)\.pt", p.name)
        if m:
            out.append((int(m.group(1)), p))
    return sorted(out)


class CSVLog:
    """Append-only CSV log; the header is taken from the existing file, else from the first row written.

    A log never stops a run: when the file cannot be opened (Windows locks a file another program has open, e.g. a CSV
    shown in Excel; a network-file-system hiccup) the append is retried for a few seconds, and if it still fails the
    rows are kept and written with the next call (or at exit), with one warning."""

    RETRIES = (0.25, 0.5, 1.0, 1.5, 2.0)                  # seconds between attempts (~5 s in all)

    def __init__(self, path: Path):
        self.path = path
        self.fields = None
        self.header_written = False
        self.pending: list[dict] = []
        self.warned = False
        if path.exists() and path.stat().st_size:
            with path.open(newline="") as f:
                self.fields = next(csv.reader(f), None)
            self.header_written = self.fields is not None
        atexit.register(self.flush)

    def write(self, rows: list[dict] | dict) -> None:
        rows = [rows] if isinstance(rows, dict) else rows
        if not rows:
            return
        if self.fields is None:
            self.fields = list(rows[0].keys())
        self.pending.extend(rows)
        self.flush(retries=self.RETRIES)

    def flush(self, retries=(0.25, 0.5)) -> bool:
        """Append the pending rows (retrying a locked file); False if they are still pending."""
        if not self.pending:
            return True
        for wait in (0.0, *retries):
            if wait:
                time.sleep(wait)
            try:
                with self.path.open("a", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=self.fields, extrasaction="ignore", restval="")
                    if not self.header_written:
                        w.writeheader()
                    for r in self.pending:
                        w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
                self.header_written = True
                self.pending.clear()
                return True
            except OSError as e:                          # locked / unavailable: try again, else keep the rows
                err = e
        if not self.warned:
            warnings.warn(f"{self.path}: not writable ({err}); {len(self.pending)} row(s) kept and written with the "
                          f"next append (close the file if it is open in another program)", stacklevel=3)
            self.warned = True
        return False
