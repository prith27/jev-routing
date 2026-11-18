"""Bootstrap CIs over test queries and the four reporting groups (HLD 9, 5.6)."""
from __future__ import annotations

from typing import Callable

import numpy as np

GROUPS = ("all_raw", "all_reweighted", "hard", "regular")


def bootstrap_draws(fn: Callable[[np.ndarray], dict], n: int, n_boot: int = 1000, seed: int = 42) -> list[dict]:
    """fn(idx) evaluated on `n_boot` resamples of range(n) with replacement. Same seed + same n => same resamples,
    which is what makes paired differences across routers, modes and ladders meaningful."""
    rng = np.random.default_rng(seed)
    return [fn(rng.integers(0, n, size=n)) for _ in range(n_boot)]


def percentile_ci(values, alpha: float = 0.05) -> tuple[float, float]:
    v = np.array([x for x in values if x is not None and not np.isnan(x)], float)
    return (float(np.quantile(v, alpha / 2)), float(np.quantile(v, 1 - alpha / 2))) if len(v) else (np.nan, np.nan)


def bootstrap_ci(fn: Callable[[np.ndarray], dict], n: int, n_boot: int = 1000, seed: int = 42,
                 alpha: float = 0.05) -> dict:
    """fn(idx) -> {metric: float}, evaluated on `idx` = a resample of range(n) with replacement.

    Returns {metric: (point, lo, hi)}: point on the full sample, percentile CI from the resamples.
    NaN resamples (e.g. a resample with one class for AUROC) are ignored for that metric.
    """
    point = fn(np.arange(n))
    draws = bootstrap_draws(fn, n, n_boot, seed)
    return {k: (p, *percentile_ci([d[k] for d in draws], alpha)) for k, p in point.items()}


def group_masks(groups: np.ndarray) -> dict[str, np.ndarray]:
    """Boolean masks over queries for hard / regular. `all_*` use every query."""
    g = np.asarray(groups)
    return {"all_raw": np.ones(len(g), bool), "all_reweighted": np.ones(len(g), bool),
            "hard": g == "hard", "regular": g == "regular"}
