"""Shared HTTP transport for both providers, so retries, auth and usage parsing live here once.

  * OpenRouterClient: used for Jev only (Decisions API). OpenRouter reports the cost of every call.
  * OpenAIClient: used directly for the prompted-LLM router and embeddings (the OpenRouter workspace
    guardrail blocks OpenAI models). OpenAI responses carry token counts but NO cost, so OpenAI spend
    is estimated from tokens x the configured list price and logged as `estimated`.

Facts used, from openrouter.ai/docs (read 2026-11-18):
  * Jev: POST /api/alpha/decisions  {model, state, questions}  -> {id, model, provider, answers, usage}
    (alpha: the shape may change). Models: typesafe/jev-1.13 (pinned slug), ~typesafe/jev-latest (floating alias).
  * Chat: POST /api/v1/chat/completions. Embeddings: POST /api/v1/embeddings (OpenAI-compatible).
  * Every response carries usage.cost in credits (1 credit = 1 USD). Decisions usage uses
    input_tokens/output_tokens; chat uses prompt_tokens/completion_tokens.
  * GET /api/v1/key returns this key's usage and limit, used to reconcile our spend log against OpenRouter's.
"""
from __future__ import annotations

import random
import time
from typing import Callable

import httpx

BASE_URL = "https://openrouter.ai/api"
OPENAI_BASE_URL = "https://api.openai.com"
RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 524, 529}


class OpenRouterError(RuntimeError):
    pass


def parse_usage(resp: dict) -> tuple[int, int, float | None]:
    """(input_tokens, output_tokens, reported_cost_usd or None) from either response shape."""
    u = (resp or {}).get("usage") or {}
    tin = u.get("input_tokens", u.get("prompt_tokens", 0)) or 0
    tout = u.get("output_tokens", u.get("completion_tokens", 0)) or 0
    cost = u.get("cost")
    return int(tin), int(tout), (float(cost) if cost is not None else None)


def require_usage(resp: dict, where: str = "response") -> None:
    """Halt on a response that reports neither token usage nor a cost: booking it would silently record $0."""
    u = (resp or {}).get("usage")
    if not isinstance(u, dict) or not any(k in u for k in ("cost", "input_tokens", "prompt_tokens")):
        raise OpenRouterError(f"{where} carried no usage or cost; refusing to treat a paid call as free")


class ApiClient:
    """Bearer-auth JSON client with retry/backoff. Subclasses set the default base URL and key name."""
    default_base_url = BASE_URL
    key_name = "OPENROUTER_API_KEY"

    def __init__(self, api_key: str, base_url: str | None = None, client: httpx.Client | None = None,
                 max_retries: int = 6, sleep: Callable[[float], None] = time.sleep, timeout: float = 180.0):
        if not api_key:
            raise OpenRouterError(f"{self.key_name} is empty; add it to .env")
        self.api_key, self.base_url = api_key, (base_url or self.default_base_url).rstrip("/")
        self.client = client or httpx.Client(timeout=timeout)
        self.max_retries, self._sleep = max_retries, sleep
        self.n_http = 0

    def request(self, method: str, path: str, json: dict | None = None, params: dict | None = None) -> dict:
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        last = None
        for attempt in range(self.max_retries + 1):
            try:
                r = self.client.request(method, self.base_url + path, json=json, params=params, headers=headers)
                self.n_http += 1
            except httpx.TransportError as e:
                r, last = None, f"transport error: {type(e).__name__}"
            if r is not None:
                if r.status_code == 200:
                    return r.json()
                last = f"HTTP {r.status_code}: {r.text[:200]}"
                if r.status_code not in RETRY_STATUS:       # 400/401/402/403/404/413 will not improve on retry
                    raise OpenRouterError(f"{method} {path} failed with {last}")
            if attempt == self.max_retries:
                raise OpenRouterError(f"{method} {path} failed after {self.max_retries + 1} attempts ({last})")
            wait = 2.0 ** attempt + random.random()
            ra = r.headers.get("retry-after", "") if r is not None else ""
            if ra.replace(".", "", 1).isdigit():
                wait = max(wait, float(ra))
            self._sleep(wait)
        raise AssertionError("unreachable")

    def post(self, path: str, body: dict) -> dict:
        return self.request("POST", path, json=body)

    def get(self, path: str, params: dict | None = None) -> dict:
        return self.request("GET", path, params=params)



class OpenAIClient(ApiClient):
    default_base_url = OPENAI_BASE_URL
    key_name = "OPENAI_API_KEY"


class OpenRouterClient(ApiClient):
    def key_info(self) -> dict:
        """usage / limit / limit_remaining for this key (credits)."""
        return self.get("/v1/key")["data"]

    def key_usage(self) -> float:
        """All-time credits spent on this key. Use before/after a run to reconcile against the spend log."""
        return float(self.key_info()["usage"])
