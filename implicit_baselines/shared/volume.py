"""Moved to cardiac_eval/volume.py (whole-subject montages / NIfTI; shared with gaussgen). This name stays an alias of that module,
so existing imports keep working."""
import sys

from cardiac_eval import volume as _m

sys.modules[__name__] = _m
