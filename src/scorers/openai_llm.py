"""R2 stated-probability and R3 logprob scorers over the OpenAI Chat Completions API (HLD 8.2).

Called directly with OPENAI_API_KEY (the OpenRouter workspace guardrail blocks OpenAI models). The same code can
run through OpenRouter with `via_openrouter=True`, which adds `provider.require_parameters` so a provider that
drops response_format / logprobs is never chosen. The model is chosen in Phase 0 (cheapest that supports structured
outputs and logprobs). Model quirks (temperature support, max_tokens vs max_completion_tokens) are config.

Cost: OpenAI responses report tokens but no cost, so cost is estimated from tokens x the configured list price
(SpendTracker prices, router "openai_stated" / "openai_logprob") and stored with the cached response and score rows.
A query-only row is one call per (query, ladder model), because the output is a probability about a
named model. An unparseable reply is retried once with a stricter prompt; both calls are charged.
"""
from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from .. import prompts
from ..cache import JsonlCache, SpendTracker, cache_key
from .base import clip_p
from .openrouter import ApiClient, OpenRouterError, parse_usage, require_usage

CHAT_PATH = "/v1/chat/completions"


# ----------------------------------------------------------------------------- request / parse (pure)
def chat_body(model: str, messages: list[dict], kind: str, temperature: float | None = 0.0,
              max_tokens: int = 40, max_tokens_param: str = "max_tokens", via_openrouter: bool = False,
              extra: dict | None = None) -> dict:
    body: dict = {"model": model, "messages": messages, **(extra or {})}
    if via_openrouter:
        body["provider"] = {"require_parameters": True}
    if temperature is not None:
        body["temperature"] = temperature
    if kind == "stated":
        body["response_format"] = {"type": "json_schema", "json_schema": prompts.P_SCHEMA}
        body[max_tokens_param] = max_tokens
    elif kind == "logprob":
        body.update({"logprobs": True, "top_logprobs": 10, max_tokens_param: 1})
    else:
        raise ValueError("kind must be 'stated' or 'logprob'")
    return body


def parse_stated(resp: dict) -> float:
    """p_correct from a structured-output reply; NaN if absent, non-numeric or outside [0, 1]."""
    try:
        v = float(json.loads(resp["choices"][0]["message"]["content"])["p_correct"])
    except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError):
        return float("nan")
    return clip_p(v) if 0.0 <= v <= 1.0 else float("nan")


def parse_logprob(resp: dict) -> float:
    """exp(lp_yes) / (exp(lp_yes) + exp(lp_no)) over the first token's top logprobs; NaN unless both appear."""
    try:
        tops = resp["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
    except (KeyError, IndexError, TypeError):
        return float("nan")
    best: dict[str, float] = {}
    for t in tops:
        tok = str(t["token"]).strip().lower()
        if tok in ("yes", "no") and tok not in best:        # keep the highest-probability variant of each
            best[tok] = float(t["logprob"])
    if "yes" not in best or "no" not in best:
        return float("nan")
    y, n = math.exp(best["yes"]), math.exp(best["no"])
    return clip_p(y / (y + n))


class OpenAIScorer:
    def __init__(self, client: ApiClient, model: str, cache: JsonlCache, spend: SpendTracker | None = None,
                 kind: str = "stated", prompt_version: str = "v1", temperature: float | None = 0.0,
                 max_tokens_param: str = "max_tokens", workers: int = 8, router: str | None = None,
                 via_openrouter: bool = False, max_tokens: int = 40, extra_body: dict | None = None):
        self.client, self.model, self.cache, self.spend = client, model, cache, spend
        self.kind, self.prompt_version, self.temperature, self.max_tokens_param = kind, prompt_version, temperature, max_tokens_param
        self.workers, self.via_openrouter = workers, via_openrouter
        self.repeat = 0     # >0 re-asks identical requests as independent draws (cache-key suffix), for noise measurement
        self.n_truncated = 0   # calls that hit the output limit (cached as NaN)
        self.max_tokens, self.extra_body = max_tokens, dict(extra_body or {})   # e.g. {"reasoning_effort": "low"} for reasoning models
        self.router = router or ("openai_stated" if kind == "stated" else "openai_logprob")

    def body_for(self, inp: prompts.PromptInput, mode: str, strict: bool = False) -> dict:
        msgs = prompts.openai_messages(inp, self.kind, mode, self.prompt_version, strict)
        budget = self.max_tokens * 2 if (strict and self.kind == "stated") else self.max_tokens   # the retry gets twice the room
        return chat_body(self.model, msgs, self.kind, self.temperature, budget, self.max_tokens_param,
                         via_openrouter=self.via_openrouter, extra=self.extra_body)

    def key_for(self, body: dict, mode: str) -> str:
        return cache_key(self.router, self.model, f"{mode}-{self.prompt_version}" + (f"-rep{self.repeat}" if self.repeat else ""),
                         json.dumps(body, sort_keys=True))

    def _parse(self, resp: dict) -> float:
        return parse_stated(resp) if self.kind == "stated" else parse_logprob(resp)

    def call(self, body: dict, mode: str) -> dict:
        """Cached request. Returns {"response", "input_tokens", "output_tokens", "cost_usd"}. cost_usd is the provider-reported
        cost if present (OpenRouter), else the estimate from tokens x configured price (direct OpenAI)."""
        key = self.key_for(body, mode)
        rec = self.cache.get(key)
        if rec is None:
            try:
                resp = self.client.post(CHAT_PATH, body)
            except OpenRouterError as e:
                if "HTTP 400" in str(e) and ("output limit" in str(e) or "max_tokens" in str(e)):
                    # A reasoning model spent its whole token budget before answering. OpenAI returns no usage for this,
                    # so the cost is unknown; record it as an unparseable (NaN) result and never re-ask.
                    self.n_truncated += 1
                    rec = {"response": {"error": "output_limit"}, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "truncated": True}
                    self.cache.put(key, rec)
                    return rec
                raise
            require_usage(resp, "OpenAI chat response")
            tin, tout, reported = parse_usage(resp)
            usd, _ = (self.spend.resolve(self.router, tin, tout, reported) if self.spend else (reported if reported is not None else float("nan"), "reported"))
            rec = {"response": resp, "input_tokens": tin, "output_tokens": tout, "cost_usd": usd}
            self.cache.put(key, rec)                                    # cache BEFORE booking spend: the cap may raise
            if self.spend is not None:
                self.spend.add(self.router, tin, tout, label=mode, usd=reported)
        return rec

    def score_one(self, row: dict, mode: str) -> tuple[float, float]:
        """(p, cost_usd) for one pair. Unparseable output is retried once with a stricter prompt, then NaN (HLD 14)."""
        inp = prompts.PromptInput.from_row(row, mode)
        rec = self.call(self.body_for(inp, mode), mode)
        p, cost = self._parse(rec["response"]), rec["cost_usd"]
        if np.isnan(p):
            rec2 = self.call(self.body_for(inp, mode, strict=True), mode)
            p, cost = self._parse(rec2["response"]), cost + rec2["cost_usd"]
        return p, cost

    def _frame(self, mode: str, ladder: str, rows: list[dict], res: list[tuple[float, float]]) -> pd.DataFrame:
        return pd.DataFrame({"router": self.router, "mode": mode, "ladder": ladder, "variant": self.prompt_version,
                             "qid": [r["qid"] for r in rows], "model": [r["model"] for r in rows],
                             "p": [x[0] for x in res], "cost_usd": [x[1] for x in res]})

    def score_qo(self, queries: pd.DataFrame, ladder_models: list[str], ladder: str) -> pd.DataFrame:
        """One call per (query, ladder model), since the prompt names the candidate model."""
        rows = [dict(r, model=m) for r in queries.to_dict("records") for m in ladder_models]
        with ThreadPoolExecutor(self.workers) as ex:
            res = list(ex.map(lambda j: self.score_one(j, "qo"), rows))
        return self._frame("qo", ladder, rows, res)

    def score_qa(self, pairs: pd.DataFrame, ladder_models: list[str], ladder: str) -> pd.DataFrame:
        rows = [r for r in pairs.to_dict("records") if r["model"] in ladder_models]
        with ThreadPoolExecutor(self.workers) as ex:
            res = list(ex.map(lambda r: self.score_one(r, "qa"), rows))
        return self._frame("qa", ladder, rows, res)
