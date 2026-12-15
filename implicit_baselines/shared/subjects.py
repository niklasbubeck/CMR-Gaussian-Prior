"""Moved to cardiac_eval/subjects.py (subject selection and split lists; shared with gaussgen). This name stays an alias of that module,
so existing imports keep working."""
import sys

from cardiac_eval import subjects as _m

sys.modules[__name__] = _m
