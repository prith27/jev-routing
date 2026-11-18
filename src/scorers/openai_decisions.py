"""R7 OpenAI Decisions scorer (gpt-6-luna), the same-interface comparator for Jev.

  POST https://api.openai.com/v1/decisions   (docs: developers.openai.com/api/docs/guides/decisions, 2026-11-18)
  body  {"model": "gpt-6-luna", "input": str, "questions": [{"type": "choice", "name": ..., "instructions": ...,
         "choices": [{"value": "yes", "description": ...}, {"value": "no", ...}]}]}
  reply {"model", "answers": [{"type": "choice", "name", "choice", "probabilities": [{"value", "probability"}],
         "confidence"}], "usage": {"input_tokens", "input_tokens_details": {"cached_tokens", "cache_write_tokens"},
         "output_tokens", ...}}
  A `predicate` question returns {"type": "predicate", "name", "probability"} instead. A declined question comes
  back as type "refusal" and is scored NaN.

Question texts are identical to Jev's (prompts.JEV_QUESTIONS), so R1 and R7 differ only in the model.

Cost: the response reports tokens but no cost. Output tokens are not charged; input is $0.10 per 1M with cached
input at a discount (cache reads are included in input_tokens). Estimated cost =
(input - cached) x input price + cached x cached price, logged `estimated`. Same call-shape as Jev: one call per
query in query-only mode (cost charged at rung 1), one per (query, model) pair in query+answer mode.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from .. import prompts
from ..cache import JsonlCache, SpendTracker, cache_key
from .base import clip_p, make_rows
from .openrouter import ApiClient, parse_usage, require_usage

ROUTER = "openai_decisions"
PATH = "/v1/decisions"


def parse_answer(answer: dict | None) -> float:
    """P(yes) from a choice answer, or the probability of a predicate answer; NaN for refusals or odd shapes."""
    try:
        if answer["type"] == "predicate":
            return clip_p(float(answer["probability"]))
        if answer["type"] == "choice":
            probs = {str(p["value"]).lower(): float(p["probability"]) for p in answer["probabilities"]}
            return clip_p(probs["yes"])
    except (KeyError, TypeError, ValueError, AttributeError):
        pass
    return float("nan")


def answers_by_name(resp: dict) -> dict[str, dict]:
    return {a.get("name"): a for a in (resp.get("answers") or []) if isinstance(a, dict)}


def estimate_cost(resp: dict, price_in: float, price_cached: float, price_out: float = 0.0) -> float:
    """USD from the usage object: uncached input at full price, cache reads at the discount, output as priced (0)."""
    u = resp.get("usage") or {}
    tin, tout = int(u.get("input_tokens", 0) or 0), int(u.get("output_tokens", 0) or 0)
    cached = int((u.get("input_tokens_details") or {}).get("cached_tokens", 0) or 0)
    return ((tin - cached) * price_in + cached * price_cached + tout * price_out) / 1e6


class OpenAIDecisionsScorer:
    def __init__(self, client: ApiClient, model: str, cache: JsonlCache, spend: SpendTracker | None = None,
                 prompt_version: str = "v1", qtype: str = "choice", workers: int = 8,
                 price_in: float = 0.10, price_cached: float = 0.01, price_out: float = 0.0, path: str = PATH):
        if qtype not in ("choice", "predicate"):
            raise ValueError("qtype must be 'choice' or 'predicate'")
        self.client, self.model, self.cache, self.spend = client, model, cache, spend
        self.prompt_version, self.qtype, self.workers, self.path = prompt_version, qtype, workers, path
        self.prices = (price_in, price_cached, price_out)
        self.variant = prompt_version if qtype == "choice" else f"{prompt_version}-predicate"
        self.served_models: set[str] = set()
        self.repeat = 0     # >0 re-asks identical requests as independent draws (cache-key suffix), for determinism checks

    def call(self, body: dict, mode: str) -> dict:
        """Cached request. Returns {"response", "input_tokens", "output_tokens", "cost_usd"}."""
        key = cache_key(ROUTER, self.model, f"{mode}-{self.variant}" + (f"-rep{self.repeat}" if self.repeat else ""),
                        json.dumps(body, sort_keys=True, ensure_ascii=False))
        rec = self.cache.get(key)
        if rec is None:
            resp = self.client.post(self.path, body)
            require_usage(resp, "OpenAI Decisions response")
            tin, tout, reported = parse_usage(resp)
            est = estimate_cost(resp, *self.prices) if reported is None else None
            usd, _ = self.spend.resolve(ROUTER, tin, tout, reported, est) if self.spend else (reported if reported is not None else est, "estimated")
            rec = {"response": resp, "input_tokens": tin, "output_tokens": tout, "cost_usd": usd}
            self.cache.put(key, rec)                                    # cache BEFORE booking spend: the cap may raise
            if self.spend is not None:
                self.spend.add(ROUTER, tin, tout, label=mode, usd=reported, estimate_usd=est)
        if rec["response"].get("model"):
            self.served_models.add(rec["response"]["model"])
        return rec

    def score_qo(self, queries: pd.DataFrame, ladder_models: list[str], ladder: str) -> pd.DataFrame:
        """One call per query; one question per ladder model. queries needs qid, query."""
        def one(row) -> tuple[list[float], float]:
            body = prompts.openai_decisions_request(prompts.PromptInput.from_row(row, "qo"), "qo", self.prompt_version,
                                                    self.model, ladder_models, self.qtype)
            rec = self.call(body, "qo")
            ans = answers_by_name(rec["response"])
            return [parse_answer(ans.get(f"m{i}")) for i in range(len(ladder_models))], rec["cost_usd"]

        rows = list(queries.to_dict("records"))
        with ThreadPoolExecutor(self.workers) as ex:
            res = list(ex.map(one, rows))
        P = np.array([r[0] for r in res], float)
        costs = np.zeros_like(P)
        costs[:, 0] = [r[1] for r in res]            # the single call is always paid: charge it at rung 1
        return make_rows(ROUTER, "qo", ladder, self.variant, [r["qid"] for r in rows], ladder_models, P, costs)

    def score_qa(self, pairs: pd.DataFrame, ladder_models: list[str], ladder: str) -> pd.DataFrame:
        """One call per (query, model). pairs needs qid, query, model, prediction, raw_output_tail."""
        def one(row) -> tuple[float, float]:
            body = prompts.openai_decisions_request(prompts.PromptInput.from_row(row, "qa"), "qa", self.prompt_version,
                                                    self.model, qtype=self.qtype)
            rec = self.call(body, "qa")
            return parse_answer(answers_by_name(rec["response"]).get("q")), rec["cost_usd"]

        rows = [r for r in pairs.to_dict("records") if r["model"] in ladder_models]
        with ThreadPoolExecutor(self.workers) as ex:
            res = list(ex.map(one, rows))
        return pd.DataFrame({"router": ROUTER, "mode": "qa", "ladder": ladder, "variant": self.variant,
                             "qid": [r["qid"] for r in rows], "model": [r["model"] for r in rows],
                             "p": [x[0] for x in res], "cost_usd": [x[1] for x in res]})
