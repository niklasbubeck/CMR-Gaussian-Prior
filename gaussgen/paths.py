"""Where the data lives. Every location comes from an environment variable (template:
`configs/paths.env.example`); the repository itself holds no UK Biobank data, no subject ids and no
checkpoints. Relative defaults resolve against the working directory, i.e. the repository root.

    GAUSSGEN_UKBB_ROOT    per-subject UK Biobank CMR folders (<eid>/sa_cropped.nii.gz, la_*.nii.gz, seg_*)
    GAUSSGEN_LMDB_ROOT    packed LMDB stores (targets, ED images, semantic features)
    GAUSSGEN_DATA_ROOT    everything derived: frames, splits, channel statistics, fits
    GAUSSGEN_FRAMES_ROOT  per-subject frame metadata; default DATA_ROOT/frg_frames
    GAUSSGEN_CALID_ROOT   CaLID code + checkpoints (baseline only)
"""
import os
from pathlib import Path


def _p(var: str, default) -> Path:
    return Path(os.environ.get(var, str(default))).expanduser()


DATA_ROOT = _p('GAUSSGEN_DATA_ROOT', 'data')
UKBB_ROOT = _p('GAUSSGEN_UKBB_ROOT', DATA_ROOT / 'ukbb' / 'subjects')
LMDB_ROOT = _p('GAUSSGEN_LMDB_ROOT', DATA_ROOT / 'lmdb')
FRAMES_ROOT = _p('GAUSSGEN_FRAMES_ROOT', DATA_ROOT / 'frg_frames')
CALID_ROOT = _p('GAUSSGEN_CALID_ROOT', DATA_ROOT / 'calid')
SPLITS_DIR = DATA_ROOT / 'splits'


def eval_subjects(name: str = 'std10') -> list[str]:
    """Fixed evaluation subject lists (`DATA_ROOT/splits/eval_<name>.txt`, one id per line). Written locally;
    ids are never stored in the repository."""
    f = SPLITS_DIR / f'eval_{name}.txt'
    if not f.exists():
        raise FileNotFoundError(f'{f} missing: write the evaluation subjects there, one id per line')
    return f.read_text().split()
