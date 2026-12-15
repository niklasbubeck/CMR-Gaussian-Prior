"""Moved to cardiac_eval/sax.py (the evaluation data: SaxSet, planes; shared with gaussgen). This name stays an alias of that module,
so existing imports keep working."""
import sys

from cardiac_eval import sax as _m

sys.modules[__name__] = _m
