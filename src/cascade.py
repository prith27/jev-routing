"""Ladder simulator with both cost rules and optional router cost (HLD 7).

Arrays, for N queries and a ladder of K rungs (cheapest first):
  P[q, k]            router confidence that rung k's answer is correct, in (0, 1)
  C[q, k]            1 if rung k answers q correctly
  cost[q, k]         dollars to run rung k on q
  router_cost[q, k]  dollars charged if rung k is *scored* (default 0)
  w[q]               optional query weights (reweighting to the natural hard/regular ratio)

Policy for threshold tau: accept the first rung k with P[q, k] >= tau; the last rung always
accepts and is never scored (there is no decision left to make).

Cost rules (HLD 7.1, 7.2):
  "qo"  query-only / routing: pay only for the accepted model.
  "qa"  query+answer / cascade: pay for every model run up to and including the accepted one.
In both, router cost is paid for every rung that was scored (rungs 0..min(accepted, K-2)).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MODES = ("qo", "qa")


def _check(P, C, cost):
    P, C, cost = np.asarray(P, float), np.asarray(C, float), np.asarray(cost, float)
    if not (P.shape == C.shape == cost.shape and P.ndim == 2):
        raise ValueError("P, C and cost must be 2-D arrays of the same shape")
    if np.isnan(P).any():
        raise ValueError("NaN scores: drop NaN pairs consistently across routers before simulating")
    return P, C, cost


def _wmean(x: np.ndarray, w: np.ndarray | None, axis: int = -1) -> np.ndarray:
    return x.mean(axis=axis) if w is None else (x * w).sum(axis=axis) / w.sum()


def effective_cost(cost: np.ndarray, mode: str) -> np.ndarray:
    """Cost of ending at rung k: own cost (qo) or cumulative cost up to k (qa)."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    return np.asarray(cost, float) if mode == "qo" else np.cumsum(cost, axis=1)


def accepted_rung(P: np.ndarray, taus: np.ndarray) -> np.ndarray:
    """(T, N) index of the accepted rung for each tau and query."""
    K = P.shape[1]
    taus = np.asarray(taus, float)
    if K == 1:
        return np.zeros((len(taus), P.shape[0]), dtype=int)
    ok = P[None, :, : K - 1] >= taus[:, None, None]          # (T, N, K-1)
    return np.where(ok.any(axis=2), ok.argmax(axis=2), K - 1)


def simulate(P, C, cost, mode: str, taus, router_cost=None, include_router_cost: bool = True,
             w=None, chunk: int = 256) -> pd.DataFrame:
    """Simulate the ladder at each tau. Returns tau, acc, cost, router_cost, mean_rung (0-based)."""
    P, C, cost = _check(P, C, cost)
    N, K = P.shape
    w = None if w is None else np.asarray(w, float)
    eff = effective_cost(cost, mode)
    if router_cost is None or not include_router_cost:
        rc_cum = np.zeros((N, K))
    else:
        rc_cum = np.cumsum(np.asarray(router_cost, float), axis=1)
    taus = np.asarray(taus, float)
    rows = []
    for s in range(0, len(taus), chunk):
        t = taus[s:s + chunk]
        a = accepted_rung(P, t)                                  # (T, N)
        scored = np.minimum(a, max(K - 2, 0))
        acc = _wmean(C[np.arange(N)[None, :], a], w)
        mc = _wmean(eff[np.arange(N)[None, :], a], w)
        rc = _wmean(rc_cum[np.arange(N)[None, :], scored], w)
        mr = _wmean(a.astype(float), w)
        rows.append(pd.DataFrame({"tau": t, "acc": acc, "model_cost": mc, "router_cost": rc,
                                  "cost": mc + rc, "mean_rung": mr}))
    return pd.concat(rows, ignore_index=True)


def tau_grid(P: np.ndarray | None = None, step: float = 0.005, include_unique: bool = True) -> np.ndarray:
    """0..1 in `step`, plus every unique score, plus a value above 1 so the last rung is always reached."""
    g = np.round(np.arange(0.0, 1.0 + step / 2, step), 10)
    parts = [g, [1.0 + 1e-6]]
    if include_unique and P is not None:
        parts.append(np.unique(np.asarray(P, float)))
    return np.unique(np.concatenate(parts))


# ----------------------------------------------------------------------------- references
def best_single(C, cost, w=None) -> dict:
    """Highest-accuracy single rung (ties broken by lower cost). Router cost is zero by construction."""
    C, cost = np.asarray(C, float), np.asarray(cost, float)
    acc = _wmean(C.T, w)
    mc = _wmean(cost.T, w)
    k = min(range(C.shape[1]), key=lambda j: (-acc[j], mc[j], j))
    return {"rung": int(k), "acc": float(acc[k]), "cost": float(mc[k])}


def oracle_point(C, cost, mode: str, w=None) -> dict:
    """Accept the cheapest correct rung; if none is correct, the last rung (HLD 8.6)."""
    C, cost = np.asarray(C, float), np.asarray(cost, float)
    N, K = C.shape
    first_ok = np.where(C.any(axis=1), C.argmax(axis=1), K - 1)
    eff = effective_cost(cost, mode)
    return {"acc": float(_wmean(C[np.arange(N), first_ok], w)),
            "cost": float(_wmean(eff[np.arange(N), first_ok], w))}


def oracle_frontier(C, cost, mode: str, w=None, n_lambda: int = 600) -> pd.DataFrame:
    """Upper frontier of (cost, accuracy) for any router with perfect knowledge of correctness.

    For each Lagrange multiplier lam, every query independently picks the rung maximizing
    correct - lam * cost (a router may stop at any rung). The resulting points are vertices of
    the upper concave hull; between vertices, mixing policies gives straight lines, so no real
    router can sit above the piecewise-linear curve through these points.
    """
    C = np.asarray(C, float)
    eff = effective_cost(cost, mode)
    scale = 1.0 / max(float(eff.mean()), 1e-12)
    lams = np.concatenate([[0.0], np.geomspace(1e-4 * scale, 1e4 * scale, n_lambda)])
    pts = set()
    N = C.shape[0]
    for lam in lams:
        util = C - lam * eff
        if lam == 0.0:   # maximize accuracy, then cheapest
            util = C - 1e-12 * eff
        k = util.argmax(axis=1)
        pts.add((float(_wmean(eff[np.arange(N), k], w)), float(_wmean(C[np.arange(N), k], w))))
    df = pd.DataFrame(sorted(pts), columns=["cost", "acc"])
    # keep only the upper-left Pareto-increasing points
    df = df[df["acc"] >= df["acc"].cummax() - 1e-15].drop_duplicates("acc", keep="first")
    return df.reset_index(drop=True)


def random_curve(C, cost, mode: str, w=None, n_pi: int = 101) -> pd.DataFrame:
    """Expected (cost, acc) when each non-final rung accepts with probability pi (swept 0..1)."""
    C, cost = np.asarray(C, float), np.asarray(cost, float)
    K = C.shape[1]
    acc_k = _wmean(C.T, w)
    cost_k = _wmean(effective_cost(cost, mode).T, w)
    rows = []
    for pi in np.linspace(0, 1, n_pi):
        pa = np.array([(1 - pi) ** k * pi for k in range(K - 1)] + [(1 - pi) ** (K - 1)])
        rows.append({"pi": pi, "acc": float(pa @ acc_k), "cost": float(pa @ cost_k)})
    return pd.DataFrame(rows)


def norm_bounds(C, cost, mode: str, best_rung: int, w=None) -> tuple[float, float]:
    """(cost_lo, cost_hi) for normalizing cost: 0 = cheapest rung only; 1 = Best Single cost (qo)
    or the full-ladder cost (qa). Router cost is excluded so bounds are shared by every router."""
    cost = np.asarray(cost, float)
    lo = float(_wmean(cost[:, 0], w))
    if mode == "qo":
        hi = float(_wmean(cost[:, best_rung], w))
    else:
        hi = float(_wmean(cost.sum(axis=1), w))
    return lo, hi
