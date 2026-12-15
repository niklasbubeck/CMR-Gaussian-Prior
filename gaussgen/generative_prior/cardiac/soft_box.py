"""The soft box: U(-h, h) + N(0, s^2), the data-driven model of the fitted Gaussian centres per axis (normalised
units: 0 = the population-mean centre, 1 = the data std of the axis). Flatter than a Gaussian with short tails, as
the fitted centres are (3x closer to the data than N(0, 1) in the 1-D
Wasserstein-1 distance). Used by the 'statistics' sampler start (flow/matching.py sampler_start, --prior-xyz).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm


def soft_pdf(x, lo, hi, s):
    """Density of U(lo, hi) + N(0, s^2) (lo = hi: a Gaussian; s = 0: a hard box)."""
    if hi - lo < 1e-12:
        return norm.pdf(x, scale=s)
    if s < 1e-12:
        return np.where((x >= lo) & (x <= hi), 1.0 / (hi - lo), 0.0)
    return (norm.cdf((x - lo) / s) - norm.cdf((x - hi) / s)) / (hi - lo)


def soft_cdf(x, lo, hi, s):
    G = lambda u: u * norm.cdf(u / s) + s * norm.pdf(u / s)           # noqa: E731
    return (G(x - lo) - G(x - hi)) / (hi - lo)


def soft_sample(n, lo, hi, s, rng):
    return rng.uniform(lo, hi, n) + s * rng.standard_normal(n)


def fit_soft_box(samples: list[np.ndarray]) -> tuple[float, float]:
    """(h, s) of U(-h, h) + N(0, s^2) closest to the samples (1-D arrays of normalised values; one shared box for
    all of them: the summed 1-D Wasserstein-1 distances, from the empirical CDFs on a grid)."""
    x = np.linspace(-5, 5, 2001)
    dx = x[1] - x[0]
    ecdfs = [np.searchsorted(np.sort(v), x, side='right') / len(v) for v in samples]

    def loss(p):
        h, s = abs(p[0]) + 1e-3, abs(p[1]) + 1e-3
        F = soft_cdf(x, -h, h, s)
        return sum(np.abs(e - F).sum() * dx for e in ecdfs)
    r = minimize(loss, x0=[1.5, 0.4], method='Nelder-Mead', options=dict(xatol=1e-4, fatol=1e-6))
    return abs(r.x[0]) + 1e-3, abs(r.x[1]) + 1e-3


def fit_centres(z: np.ndarray, max_points: int = 200_000, seed: int = 0) -> tuple[list, list]:
    """Soft boxes of normalised centres z (N, 3): one (h, s) shared by x and y, one for z. -> (h[3], s[3])."""
    if len(z) > max_points:
        z = z[np.random.default_rng(seed).choice(len(z), max_points, replace=False)]
    h_xy, s_xy = fit_soft_box([z[:, 0], z[:, 1]])
    h_z, s_z = fit_soft_box([z[:, 2]])
    return [h_xy, h_xy, h_z], [s_xy, s_xy, s_z]
