"""Optimising a primitive set to one subject, and the strategies for restructuring it."""

from .fitter import FitConfig, StaticFitter
from .fitters import FITTERS, Densifier, build_densifier

__all__ = ['StaticFitter', 'FitConfig', 'build_densifier', 'FITTERS', 'Densifier']
