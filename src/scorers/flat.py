"""R5 flat signal: p[q, m] = mean train accuracy of model m, identical for every query (HLD 8.4).

Expected: low ECE (it is calibrated on average), AUROC exactly 0.5 within each rung, and no useful
cost-accuracy curve. If it shows one, the simulator has a bug.
"""
from __future__ import annotations

import pandas as pd


def flat_scores(outcomes: pd.DataFrame, queries: pd.DataFrame, models: list[str],
                ladder: str, mode: str = "qo") -> pd.DataFrame:
    """Return rows (router, mode, ladder, variant, qid, model, p, cost_usd) for every sampled query x ladder model."""
    train_ids = set(queries.loc[queries["split"] == "train", "qid"])
    acc = outcomes[outcomes["qid"].isin(train_ids)].groupby("model")["correct"].mean()
    rows = [{"router": "flat", "mode": mode, "ladder": ladder, "variant": "base",
             "qid": q, "model": m, "p": float(acc[m]), "cost_usd": 0.0}
            for q in queries["qid"] for m in models]
    return pd.DataFrame(rows)
