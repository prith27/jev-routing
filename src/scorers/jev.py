"""R1 Jev scorer (HLD 8.1), called through OpenRouter's Decisions API. The only place that knows Jev's wire format.

  POST https://openrouter.ai/api/alpha/decisions   (alpha endpoint: the shape may change)
  body  {"model": "typesafe/jev-1.13", "state": str, "questions": {id: {"type": "choice", "instructions": str,
         "criteria": {"yes": ..., "no": ...}}}}
  reply {"id", "model", "provider", "answers": {id: {"type": "choice", "choice", "confidence", "probabilities"}},
         "usage": {"input_tokens", "output_tokens", "cost"}}
We ask yes/no `choice` questions and take probabilities["yes"]. A question the provider declines comes back
as type "refusal" and is scored NaN.

Cost: usage.cost is stored with every cached response, so a cache hit replays the original per-call cost
without paying again. Per-call router cost rides on the score rows (`cost_usd`).

OpenRouter documents that requests with more than ~32,000 bytes of text run in a slower, less accurate
long-context mode. Every request is checked and counted in `n_long_context`.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from .. import prompts
from ..cache import JsonlCache, SpendTracker, cache_key
from .base import clip_p, make_rows
from .openrouter import OpenRouterClient, parse_usage, require_usage

ROUTER = "jev"
PATH = "/alpha/decisions"
LONG_CONTEXT_BYTES = 32_000


def is_floating_alias(model: str) -> bool:
    m = model.lower()
    return m.startswith("~") or "latest" in m or m.endswith("/jev") or m == "jev"


def parse_yes(answer: dict | None) -> float:
    """P(yes) from one choice answer, or NaN if the reply is a refusal or lacks the expected shape."""
    try:
        probs = {str(k).lower(): float(v) for k, v in answer["probabilities"].items()}
        return clip_p(probs["yes"])
    except (KeyError, TypeError, ValueError, AttributeError):
        return float("nan")


def request_bytes(body: dict) -> int:
    """UTF-8 size of the text Jev sees: the state plus every question's instructions and criteria."""
    q = sum(len(json.dumps(v, ensure_ascii=False).encode()) for v in body["questions"].values())
    return len(str(body["state"]).encode()) + q


class JevScorer:
    def __init__(self, client: OpenRouterClient, model: str, cache: JsonlCache, spend: SpendTracker | None = None,
                 prompt_version: str = "v1", workers: int = 8, path: str = PATH):
        if is_floating_alias(model):
            raise ValueError(f"pin a specific Jev version such as 'typesafe/jev-1.13', not the floating alias {model!r} (HLD 8.1)")
        self.client, self.model, self.cache, self.spend = client, model, cache, spend
        self.prompt_version, self.workers, self.path = prompt_version, workers, path
        self.n_long_context = 0
        self.repeat = 0     # >0 re-asks identical requests as independent draws (cache-key suffix), for noise measurement
        self.served_models: set[str] = set()      # dated builds actually used, e.g. typesafe/jev-1.13-20260917

    def call(self, body: dict, mode: str) -> dict:
        """Cached request. Returns {"response", "input_tokens", "output_tokens", "cost_usd", "long_context"}."""
        key = cache_key(ROUTER, self.model, f"{mode}-{self.prompt_version}" + (f"-rep{self.repeat}" if self.repeat else ""),
                        json.dumps(body, sort_keys=True, ensure_ascii=False))
        rec = self.cache.get(key)
        if rec is None:
            resp = self.client.post(self.path, body)
            require_usage(resp, "Jev response")
            tin, tout, reported = parse_usage(resp)
            usd, _ = (self.spend.resolve(ROUTER, tin, tout, reported) if self.spend else (reported if reported is not None else float("nan"), "reported"))
            rec = {"response": resp, "input_tokens": tin, "output_tokens": tout, "cost_usd": usd,
                   "long_context": request_bytes(body) > LONG_CONTEXT_BYTES}
            self.cache.put(key, rec)                                    # cache BEFORE booking spend: the cap may raise
            if self.spend is not None:
                self.spend.add(ROUTER, tin, tout, label=mode, usd=reported)
        self.n_long_context += bool(rec.get("long_context"))
        if rec["response"].get("model"):
            self.served_models.add(rec["response"]["model"])
        return rec

    # ------------------------------------------------------------------ scoring
    def score_qo(self, queries: pd.DataFrame, ladder_models: list[str], ladder: str) -> pd.DataFrame:
        """One call per query; one yes/no question per ladder model. queries needs qid, query."""
        def one(row) -> tuple[list[float], float]:
            body = prompts.jev_request(prompts.PromptInput.from_row(row, "qo"), "qo", self.prompt_version,
                                       self.model, ladder_models)
            rec = self.call(body, "qo")
            answers = rec["response"].get("answers", {})
            return [parse_yes(answers.get(f"m{i}")) for i in range(len(ladder_models))], rec["cost_usd"]

        rows = list(queries.to_dict("records"))
        with ThreadPoolExecutor(self.workers) as ex:
            res = list(ex.map(one, rows))
        P = np.array([r[0] for r in res], float)
        costs = np.zeros_like(P)
        costs[:, 0] = [r[1] for r in res]            # the single call is always paid: charge it at rung 1
        return make_rows(ROUTER, "qo", ladder, self.prompt_version, [r["qid"] for r in rows], ladder_models, P, costs)

    def score_qa(self, pairs: pd.DataFrame, ladder_models: list[str], ladder: str) -> pd.DataFrame:
        """One call per (query, model). pairs needs qid, query, model, prediction, raw_output_tail."""
        def one(row) -> tuple[float, float]:
            body = prompts.jev_request(prompts.PromptInput.from_row(row, "qa"), "qa", self.prompt_version, self.model)
            rec = self.call(body, "qa")
            return parse_yes(rec["response"].get("answers", {}).get("q")), rec["cost_usd"]

        rows = [r for r in pairs.to_dict("records") if r["model"] in ladder_models]
        with ThreadPoolExecutor(self.workers) as ex:
            res = list(ex.map(one, rows))
        return pd.DataFrame({"router": ROUTER, "mode": "qa", "ladder": ladder, "variant": self.prompt_version,
                             "qid": [r["qid"] for r in rows], "model": [r["model"] for r in rows],
                             "p": [x[0] for x in res], "cost_usd": [x[1] for x in res]})
