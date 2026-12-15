"""Moved to cardiac_eval/psf.py (the slice-profile PSF; shared with gaussgen). This name stays an alias of that module,
so existing imports keep working."""
import sys

from cardiac_eval import psf as _m

sys.modules[__name__] = _m
