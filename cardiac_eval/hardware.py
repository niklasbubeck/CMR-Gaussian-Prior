"""
The hardware a fit ran on, recorded so fit times stay comparable: every timed baseline of the compression study is
timed on the cluster's A40 (REFERENCE_GPU); runs that ran elsewhere (e.g. the SIREN test reruns and the metalearn
fine-tunes, moved to any GPU on 2026-11-19) take their A40 time from a reference run with the same per-step work
(scripts/analysis/plot_cohort_vs_single.py).

  record(device)            the GPU (name, memory), host, CUDA / torch versions, SLURM job / array task / partition /
                            node of this process, and the time
  add_segment(folder, ...)  appends record() to <folder>/hardware.json {"segments": [...]}: one segment per process
                            that worked on the folder (a resumed or sharded fit may continue on other hardware);
                            written by the fitting loops -- per subject (implicit_baselines/shared/per_subject.py,
                            gaussgen's fit.py) and per run (the cohort trainers) -- and, for runs that finished before
                            2026-11-19, from sacct (backfilled: true)
  gpus(folder) / on_reference(folder)   what a folder's segments say: the GPU names; True / False / None (no record)
"""
from __future__ import annotations

import json
import os
import socket
import time
from pathlib import Path

FILE = "hardware.json"
REFERENCE_GPU = "A40"
_SLURM = {"job_id": "SLURM_JOB_ID", "array_job_id": "SLURM_ARRAY_JOB_ID", "array_task_id": "SLURM_ARRAY_TASK_ID",
          "job_name": "SLURM_JOB_NAME", "partition": "SLURM_JOB_PARTITION", "node": "SLURMD_NODENAME"}


def record(device=None) -> dict:
    """This process's hardware: GPU name and memory (or 'cpu'), host, CUDA / torch versions, the SLURM job fields
    that are set, the time."""
    import torch
    out = dict(host=socket.gethostname(), torch=torch.__version__, cuda=torch.version.cuda,
               time=time.strftime("%Y-%m-%d %H:%M:%S"))
    dev = torch.device(device) if device is not None else None
    if torch.cuda.is_available() and (dev is None or dev.type == "cuda"):
        i = dev.index if dev is not None and dev.index is not None else torch.cuda.current_device()
        out.update(gpu=torch.cuda.get_device_name(i),
                   gpu_memory_gb=round(torch.cuda.get_device_properties(i).total_memory / 2 ** 30, 1))
    else:
        out["gpu"] = "cpu"
    out.update({k: os.environ[v] for k, v in _SLURM.items() if v in os.environ})
    return out


def read(folder) -> list[dict]:
    p = Path(folder) / FILE
    return json.loads(p.read_text())["segments"] if p.exists() else []


def add_segment(folder, device=None, **extra) -> dict:
    """Append this process's record() (+ extra, e.g. start_step) to <folder>/hardware.json; returns the segment."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    seg = dict(record(device), **extra)
    segments = read(folder) + [seg]
    tmp = folder / (FILE + ".tmp")
    tmp.write_text(json.dumps(dict(segments=segments), indent=2))
    os.replace(tmp, folder / FILE)
    return seg


def gpus(folder) -> list[str]:
    """The GPU names of a folder's segments (in order, repeated as recorded)."""
    return [s.get("gpu", "?") for s in read(folder)]


def on_reference(folder, reference: str = REFERENCE_GPU) -> bool | None:
    """True if every segment ran on the reference GPU, False if any did not, None without a record."""
    g = gpus(folder)
    return None if not g else all(reference in x for x in g)
