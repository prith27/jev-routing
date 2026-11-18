"""Temperature scaling (R6, HLD 8.5): p' = sigmoid(logit(clip(p, 1e-4, 1 - 1e-4)) / T).

One T per (router, mode, ladder), fitted on VAL by minimizing negative log-likelihood: a coarse grid from 0.05 to
20 in log space, then a bounded scalar refinement. The map is monotone, so it changes calibration but cannot
change any ranking-based metric; AUROC must be identical before and after (asserted in tests).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar

CLIP = 1e-4
T_MIN, T_MAX = 0.05, 20.0


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, float), CLIP, 1 - CLIP)
    return np.log(p / (1 - p))


def apply_temperature(p, T: float) -> np.ndarray:
    z = logit(p) / T
    return 1.0 / (1.0 + np.exp(-z))


def nll(T: float, p, y, w=None) -> float:
    q = np.clip(apply_temperature(p, T), 1e-12, 1 - 1e-12)
    y = np.asarray(y, float)
    ll = y * np.log(q) + (1 - y) * np.log(1 - q)
    return float(-np.average(ll, weights=w))


def fit_temperature(p, y, w=None, n_grid: int = 200) -> float:
    """T minimizing validation NLL. NaN pairs are dropped. Returns 1.0 if y has a single class (nothing to fit)."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    ok = ~np.isnan(p)
    p, y = p[ok], y[ok]
    w = None if w is None else np.asarray(w, float)[ok]
    if len(np.unique(y)) < 2:
        return 1.0
    grid = np.geomspace(T_MIN, T_MAX, n_grid)
    vals = [nll(T, p, y, w) for T in grid]
    i = int(np.argmin(vals))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, n_grid - 1)]
    res = minimize_scalar(lambda t: nll(t, p, y, w), bounds=(lo, hi), method="bounded", options={"xatol": 1e-6})
    return float(res.x if res.fun <= vals[i] else grid[i])
