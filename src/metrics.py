"""Confidence-quality and routing metrics, threshold transfer (HLD 9).

Every function accepts optional weights `w` so the same code serves the raw sample and the
sample reweighted to the natural hard/regular ratio (HLD 5.6).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import cascade as cs

X_GRID = np.linspace(0.0, 1.0, 2001)


# ----------------------------------------------------------------------------- confidence quality
def _bin_edges_equal_width(n_bins: int) -> np.ndarray:
    return np.linspace(0.0, 1.0, n_bins + 1)


def reliability(p, y, n_bins: int = 15, w=None, adaptive: bool = False) -> pd.DataFrame:
    """Per-bin counts, mean confidence and observed accuracy (the data behind a reliability diagram)."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    w = np.ones_like(p) if w is None else np.asarray(w, float)
    if adaptive:
        order = np.argsort(p, kind="stable")
        bins = np.empty(len(p), dtype=int)
        for b, idx in enumerate(np.array_split(order, n_bins)):
            bins[idx] = b
    else:
        bins = np.clip(np.digitize(p, _bin_edges_equal_width(n_bins)[1:-1], right=False), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = bins == b
        if not m.any():
            continue
        W = w[m].sum()
        rows.append({"bin": b, "n": int(m.sum()), "weight": W,
                     "mean_p": float((p[m] * w[m]).sum() / W), "frac_correct": float((y[m] * w[m]).sum() / W)})
    return pd.DataFrame(rows)


def ece(p, y, n_bins: int = 15, w=None, adaptive: bool = False) -> float:
    r = reliability(p, y, n_bins, w, adaptive)
    return float((r["weight"] / r["weight"].sum() * (r["mean_p"] - r["frac_correct"]).abs()).sum())


def brier(p, y, w=None) -> float:
    p, y = np.asarray(p, float), np.asarray(y, float)
    return float(np.average((p - y) ** 2, weights=w))


def auroc(p, y, w=None) -> float:
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, p, sample_weight=w))


def _fast_auroc(p: np.ndarray, y: np.ndarray) -> float:
    """Rank-based AUROC (Mann-Whitney U), ties counted as one half. Same value as roc_auc_score, much faster."""
    from scipy.stats import rankdata
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auroc_within_strata(P, C, strata) -> float:
    """AUROC computed separately in every (stratum, rung) cell that has both outcomes, then averaged with cell size as
    weight. With strata = dataset this removes the between-dataset component as well as the between-model one, so a
    score that only knows which dataset a query comes from gets exactly 0.5."""
    P, C, strata = np.asarray(P, float), np.asarray(C, float), np.asarray(strata)
    vals, ws = [], []
    for s in np.unique(strata):
        m = strata == s
        for k in range(P.shape[1]):
            y = C[m, k]
            a = _fast_auroc(P[m, k], y)
            if not np.isnan(a):
                vals.append(a); ws.append(len(y))
    return float(np.average(vals, weights=ws)) if vals else float("nan")


def confidence_metrics(P, C, w=None, n_bins: int = 15) -> dict:
    """Pooled ECE, adaptive ECE, Brier, AUROC over all (q, m) pairs, plus per-rung AUROC."""
    P, C = np.asarray(P, float), np.asarray(C, float)
    N, K = P.shape
    ww = None if w is None else np.repeat(np.asarray(w, float)[:, None], K, axis=1).ravel()
    p, y = P.ravel(), C.ravel()
    out = {"ece": ece(p, y, n_bins, ww), "ece_adaptive": ece(p, y, n_bins, ww, adaptive=True),
           "brier": brier(p, y, ww), "auroc": auroc(p, y, ww)}
    for k in range(K):
        out[f"auroc_rung{k + 1}"] = auroc(P[:, k], C[:, k], None if w is None else np.asarray(w, float))
    # Pooled AUROC also rewards separating strong models from weak ones (between-model base rates),
    # which a flat signal does. The within-rung mean isolates per-query discrimination.
    out["auroc_within_rung_mean"] = float(np.nanmean([out[f"auroc_rung{k + 1}"] for k in range(K)]))
    return out


# ----------------------------------------------------------------------------- cost-accuracy curves
def _norm_x(cost, lo: float, hi: float):
    return (np.asarray(cost, float) - lo) / (hi - lo)


def envelope(x, acc, grid: np.ndarray = X_GRID) -> np.ndarray:
    """Best accuracy reachable at normalized cost <= x (step function, running max).

    Left of the cheapest point the cheapest point's accuracy is extended back to x = 0 (router
    cost makes the first point sit slightly right of 0). Points with x > 1 are ignored.
    """
    x, acc = np.asarray(x, float), np.asarray(acc, float)
    order = np.argsort(x, kind="stable")
    x, acc = x[order], acc[order]
    runmax = np.maximum.accumulate(acc)
    idx = np.searchsorted(x, grid, side="right") - 1
    env = np.where(idx >= 0, runmax[np.clip(idx, 0, None)], acc[0])
    return env


def curve_auc(points: pd.DataFrame, lo: float, hi: float) -> float:
    """Area under the (envelope of the) cost-accuracy curve over normalized cost in [0, 1]."""
    x = _norm_x(points["cost"], lo, hi)
    keep = x <= 1.0 + 1e-12
    if not keep.any():
        return float("nan")
    return float(np.trapezoid(envelope(x[keep], points["acc"][keep]), X_GRID))


def oracle_curve_auc(front: pd.DataFrame, lo: float, hi: float) -> float:
    x = _norm_x(front["cost"], lo, hi)
    return float(np.trapezoid(np.interp(X_GRID, x, front["acc"]), X_GRID))


def pareto_distance(points: pd.DataFrame, front: pd.DataFrame, lo: float, hi: float, n_samples: int = 201) -> float:
    """Mean Euclidean distance, in normalized (cost, accuracy) space, from the router's cost-accuracy
    envelope to the oracle frontier, sampled evenly along normalized cost in [0, 1].

    The envelope (not the raw tau points) is used so that many taus collapsing onto one operating
    point cannot make a router look close to the frontier by sheer repetition.
    """
    grid = np.linspace(0.0, 1.0, n_samples)
    x = _norm_x(points["cost"], lo, hi)
    keep = x <= 1.0 + 1e-12
    if not keep.any():
        return float("nan")
    env = envelope(x[keep], points["acc"][keep], grid)
    fx = _norm_x(front["cost"], lo, hi)
    fa = front["acc"].to_numpy()
    fx = np.concatenate([[-1.0], fx, [max(1.0, fx.max()) + 1.0]])
    fa = np.concatenate([[fa[0]], fa, [fa[-1]]])
    px, pa = grid[:, None], env[:, None]
    ax, ay, bx, by = fx[:-1][None], fa[:-1][None], fx[1:][None], fa[1:][None]
    dx, dy = bx - ax, by - ay
    denom = np.where(dx**2 + dy**2 == 0, 1.0, dx**2 + dy**2)
    t = np.clip(((px - ax) * dx + (pa - ay) * dy) / denom, 0, 1)
    d = np.hypot(px - (ax + t * dx), pa - (ay + t * dy))
    return float(d.min(axis=1).mean())


# ----------------------------------------------------------------------------- routing metrics
def reference_bundle(C, cost, mode: str, w=None, n_lambda: int = 600) -> dict:
    """Router-independent pieces (Best Single, cost bounds, oracle frontier). Compute once per query set and pass to
    routing_metrics for every router, which is what makes the bootstrap affordable."""
    bs = cs.best_single(C, cost, w)
    lo, hi = cs.norm_bounds(C, cost, mode, bs["rung"], w)
    return {"bs": bs, "lo": lo, "hi": hi, "front": cs.oracle_frontier(C, cost, mode, w, n_lambda=n_lambda)}


def routing_metrics(P, C, cost, mode: str, router_cost=None, include_router_cost: bool = True,
                    w=None, step: float = 0.005, include_unique: bool = True, fixed_tau: float = 0.5,
                    n_lambda: int = 600, refs: dict | None = None) -> dict:
    """All routing metrics of HLD 9.2 for one router on one set of queries. `refs` = reference_bundle(...) to reuse."""
    P, C, cost = np.asarray(P, float), np.asarray(C, float), np.asarray(cost, float)
    refs = refs or reference_bundle(C, cost, mode, w, n_lambda)
    bs, lo, hi, front = refs["bs"], refs["lo"], refs["hi"], refs["front"]
    taus = cs.tau_grid(P, step, include_unique)
    sim = cs.simulate(P, C, cost, mode, taus, router_cost, include_router_cost, w)
    auc = curve_auc(sim, lo, hi)
    o_auc = oracle_curve_auc(front, lo, hi)

    ok = sim[sim["cost"] <= bs["cost"] + 1e-12]
    gain = float(ok["acc"].max() - bs["acc"]) if len(ok) else float("nan")
    match = sim[sim["acc"] >= bs["acc"] - 1e-12]
    reached = len(match) > 0
    savings = round(float(1.0 - match["cost"].min() / bs["cost"]), 12) if reached else float("nan")
    at_fixed = cs.simulate(P, C, cost, mode, [fixed_tau], router_cost, include_router_cost, w).iloc[0]
    return {"curve_auc": auc, "oracle_auc": o_auc, "gap_to_oracle": o_auc - auc,
            "gain_over_best_single": gain, "cost_savings_at_matched_acc": savings, "matched_acc_reached": bool(reached),
            "pareto_distance": pareto_distance(sim, front, lo, hi),
            "best_single_acc": bs["acc"], "best_single_cost": bs["cost"],
            "max_acc": float(sim["acc"].max()),
            "acc_at_fixed_tau": float(at_fixed["acc"]), "cost_at_fixed_tau": float(at_fixed["cost"])}


# ----------------------------------------------------------------------------- threshold transfer
def pick_threshold(sim_val: pd.DataFrame, bs_acc: float, lo: float, hi: float, lam: float = 0.5) -> float:
    """tau* on val: among taus that match Best Single accuracy, the cheapest (ties: smallest tau).
    If none match, maximize acc - lam * normalized cost."""
    match = sim_val[sim_val["acc"] >= bs_acc - 1e-12]
    if len(match):
        return float(match.sort_values(["cost", "tau"]).iloc[0]["tau"])
    score = sim_val["acc"] - lam * _norm_x(sim_val["cost"], lo, hi)
    return float(sim_val.loc[score.idxmax(), "tau"])


def threshold_transfer(val: dict, test: dict, mode: str, lam: float = 0.5, fixed_tau: float = 0.5,
                       step: float = 0.005, include_router_cost: bool = True) -> dict:
    """Pick tau* on val, apply on test (HLD 9.3). `val`/`test` are dicts with P, C, cost and optional router_cost, w."""
    def run(d, taus):
        return cs.simulate(d["P"], d["C"], d["cost"], mode, taus, d.get("router_cost"), include_router_cost, d.get("w"))

    bs = cs.best_single(val["C"], val["cost"], val.get("w"))
    lo, hi = cs.norm_bounds(val["C"], val["cost"], mode, bs["rung"], val.get("w"))
    sim_val = run(val, cs.tau_grid(val["P"], step, True))
    tau_star = pick_threshold(sim_val, bs["acc"], lo, hi, lam)
    out = {"tau_star": tau_star}
    for name, tau in (("tuned", tau_star), ("fixed", fixed_tau)):
        v, t = run(val, [tau]).iloc[0], run(test, [tau]).iloc[0]
        out.update({f"{name}_tau": tau, f"{name}_val_acc": v["acc"], f"{name}_test_acc": t["acc"],
                    f"{name}_val_cost": v["cost"], f"{name}_test_cost": t["cost"],
                    f"{name}_acc_gap": abs(t["acc"] - v["acc"]), f"{name}_cost_gap": abs(t["cost"] - v["cost"])})
    return out
