"""Common scorer interface (HLD 12.4).

Every scorer returns a long DataFrame with SCORE_COLUMNS: one row per (query, ladder model).
`p` is the router's probability that the model's answer is correct, in (0, 1), or NaN when the
response could not be parsed. NaN pairs are excluded consistently across routers downstream.
`cost_usd` is the router's own cost if this rung is scored (HLD 7.3), taken from the provider's reported
cost. When one call scores several rungs (Jev query-only), the whole call cost sits on the first ladder
model and the others carry 0, matching `cascade.simulate`'s rule that rung 1 is always scored.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

SCORE_COLUMNS = ["router", "mode", "ladder", "variant", "qid", "model", "p", "cost_usd"]
P_CLIP = (1e-4, 1 - 1e-4)


def load_keys(env_path: str | Path | None = None) -> dict[str, str]:
    """Read OPENROUTER_API_KEY (Jev only) and OPENAI_API_KEY (prompted LLM and embeddings) from the environment
    or .env. Never prints them."""
    from dotenv import dotenv_values
    root = Path(__file__).resolve().parents[2]
    vals = dotenv_values(env_path or root / ".env")
    return {k: (os.environ.get(k) or vals.get(k) or "") for k in ("OPENROUTER_API_KEY", "OPENAI_API_KEY")}


def clip_p(p: float) -> float:
    return float("nan") if p is None or np.isnan(p) else float(min(max(p, P_CLIP[0]), P_CLIP[1]))


def make_rows(router: str, mode: str, ladder: str, variant: str, qids, models, P, costs=None) -> pd.DataFrame:
    """P and costs have shape (len(qids), len(models)). costs defaults to 0 (a router that costs nothing)."""
    P = np.asarray(P, float)
    C = np.zeros_like(P) if costs is None else np.asarray(costs, float)
    return pd.DataFrame({
        "router": router, "mode": mode, "ladder": ladder, "variant": variant,
        "qid": np.repeat(list(qids), len(models)), "model": list(models) * len(qids),
        "p": P.ravel(), "cost_usd": C.ravel()})


def validate_scores(df: pd.DataFrame) -> None:
    if list(df.columns) != SCORE_COLUMNS:
        raise ValueError(f"columns must be {SCORE_COLUMNS}, got {list(df.columns)}")
    p = df["p"].dropna()
    if ((p <= 0) | (p >= 1)).any():
        raise ValueError("p must lie strictly inside (0, 1)")
    if (df["cost_usd"].dropna() < 0).any():
        raise ValueError("cost_usd must be non-negative")
    if df.duplicated(["router", "mode", "ladder", "variant", "qid", "model"]).any():
        raise ValueError("duplicate (router, mode, ladder, variant, qid, model) rows")


def to_matrix(df: pd.DataFrame, qids: list[str], models: list[str]) -> np.ndarray:
    """Pivot one router/mode/ladder/variant slice to an (N, K) array aligned with qids and models."""
    return df.pivot(index="qid", columns="model", values="p").reindex(index=qids, columns=models).to_numpy(float)


def to_cost_matrix(df: pd.DataFrame, qids: list[str], models: list[str]) -> np.ndarray:
    """(N, K) router-cost matrix for `cascade.simulate(router_cost=...)`; missing pairs count as 0."""
    m = df.pivot(index="qid", columns="model", values="cost_usd").reindex(index=qids, columns=models)
    return m.fillna(0.0).to_numpy(float)
