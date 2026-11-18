"""R4 trained baseline: embeddings + one logistic regression per ladder model (HLD 8.3).

A reference for "what learning from labels adds", not a competitor to Jev (Jev cannot be fine-tuned).
Fit on train, tune the L2 strength C on val by Brier score (the same proper scoring rule used to
choose prompt phrasings), predict for every query.

Embeddings come from the OpenAI API (`text-embedding-3-small`, POST /v1/embeddings). The response reports tokens
but no cost, so each call's cost is estimated from tokens x the configured price and stored per text (split by
character share), so the router cost of R4 is real, not assumed zero.
"""
from __future__ import annotations

import base64
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from ..cache import JsonlCache, SpendTracker, cache_key
from .base import clip_p, make_rows
from .openrouter import ApiClient, parse_usage, require_usage

ROUTER = "trained"
EMBED_PATH = "/v1/embeddings"
EMBED_ROUTER = "openai_embedding"


def embed_texts(texts: Sequence[str], client: ApiClient, cache: JsonlCache,
                model: str = "text-embedding-3-small", spend: SpendTracker | None = None,
                batch_size: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Cached embeddings and per-text cost in USD, both in input order. Only uncached texts hit the API."""
    keys = [cache_key(EMBED_ROUTER, model, "embed", t) for t in texts]
    todo = [i for i, k in enumerate(keys) if k not in cache]
    for s in range(0, len(todo), batch_size):
        idx = todo[s:s + batch_size]
        j = client.post(EMBED_PATH, {"model": model, "input": [texts[i] for i in idx]})
        require_usage(j, "embedding response")
        tin, _, reported = parse_usage(j)
        usd, _ = spend.resolve(EMBED_ROUTER, tin, 0, reported) if spend else (reported or 0.0, "reported")
        weights = np.array([max(len(texts[i]), 1) for i in idx], float)
        for i, item, w in zip(idx, sorted(j["data"], key=lambda d: d["index"]), weights / weights.sum()):
            cache.put(keys[i], {"emb_b64": base64.b64encode(np.asarray(item["embedding"], dtype=np.float32).tobytes()).decode(),
                                "cost_usd": usd * float(w)})
        if spend is not None:
            spend.add(EMBED_ROUTER, tin, 0, label="embed", usd=reported)
    recs = [cache.get(k) for k in keys]
    emb = [np.frombuffer(base64.b64decode(r["emb_b64"]), dtype=np.float32) for r in recs]
    return np.array(emb, float), np.array([r.get("cost_usd", 0.0) for r in recs], float)


def _fit_one(X, y, train, val, C_grid) -> Callable[[np.ndarray], np.ndarray]:
    """Best-C logistic regression for one model. Falls back to the train base rate if train has one class."""
    ytr = y[train]
    if len(np.unique(ytr)) < 2:
        rate = float(ytr.mean()) if len(ytr) else 0.5
        return lambda Z: np.full(len(Z), rate)
    best, best_brier = None, np.inf
    for C in C_grid:
        m = LogisticRegression(C=C, max_iter=5000).fit(X[train], ytr)
        b = float(np.mean((m.predict_proba(X[val])[:, 1] - y[val]) ** 2)) if val.any() else 0.0
        if b < best_brier:
            best, best_brier = m, b
    return lambda Z: best.predict_proba(Z)[:, 1]


def fit_predict(X_by_model: dict[str, np.ndarray], Y: np.ndarray, models: list[str], split: np.ndarray,
                C_grid=(0.01, 0.1, 1, 10)) -> np.ndarray:
    """X_by_model[m]: (N, d) features aligned with the N queries. Y: (N, K) correctness. split: array of
    'train'/'val'/'test'. Returns (N, K) probabilities for every query from the model fit on train."""
    split = np.asarray(split)
    train, val = split == "train", split == "val"
    P = np.zeros(Y.shape)
    for k, m in enumerate(models):
        X = np.asarray(X_by_model[m], float)
        predict = _fit_one(X, Y[:, k], train, val, C_grid)
        P[:, k] = [clip_p(p) for p in predict(X)]
    return P


def score(qids: list[str], models: list[str], X_by_model: dict[str, np.ndarray], Y: np.ndarray,
          split: np.ndarray, mode: str, ladder: str, variant: str = "base", C_grid=(0.01, 0.1, 1, 10),
          costs: np.ndarray | None = None) -> pd.DataFrame:
    """costs: (N, K) embedding cost charged if each rung is scored. Query-only: the query is embedded once, so put
    its cost in column 0. Query+answer: each (query, answer) text is embedded, so one cost per column."""
    return make_rows(ROUTER, mode, ladder, variant, qids, models, fit_predict(X_by_model, Y, models, split, C_grid), costs)
