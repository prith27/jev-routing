"""Verify both keys with tiny calls. Reads .env, prints no secrets.

  make check-keys                                  # OpenRouter key + Jev call; OpenAI key + model list
  make check-keys ARGS="--openai-model <id>"       # also test structured output + logprobs on that OpenAI model

Writes nothing. Record the chosen OpenAI model, the working parameters and the list prices (with the date) in
configs/default.yaml by hand. Prints every call's cost: reported for Jev, estimated for OpenAI once prices are set.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml

from src import prompts
from src.cache import prices_from_config
from src.scorers import jev as jev_mod
from src.scorers.base import load_keys
from src.scorers.openai_llm import CHAT_PATH, chat_body, parse_logprob, parse_stated
from src.scorers import openai_decisions as od_mod
from src.scorers.openrouter import OpenAIClient, OpenRouterClient, OpenRouterError, parse_usage


def check_openrouter(c: OpenRouterClient, cfg: dict) -> None:
    k = c.key_info()
    before = float(k["usage"])
    print(f"OpenRouter key: usage ${before}, limit {k.get('limit')}, remaining {k.get('limit_remaining')}")
    j = cfg["routers"]["jev"]
    body = prompts.jev_request(prompts.PromptInput(qid="check", query="What is 2 + 2?"), "qo", "v1", j["model"], ["test-model"])
    try:
        r = c.post(j["path"], body)
    except OpenRouterError as e:
        print("Jev: FAILED:", e)
        return
    tin, tout, cost = parse_usage(r)
    print(f"Jev: OK. requested {j['model']}, served {r.get('model')} via {r.get('provider')}; tokens {tin}/{tout}; reported cost {cost}")
    print("  P(yes):", jev_mod.parse_yes(r.get("answers", {}).get("m0")))
    print("  (OpenRouter key usage can lag a few seconds; compare it with the reported cost on the next run)")


def estimate(cfg: dict, tin: int, tout: int, router: str = "openai_stated") -> str:
    p = prices_from_config(cfg).get(router)
    return "n/a (price still TBD in config)" if p is None else f"${tin * p[0] / 1e6 + tout * p[1] / 1e6:.8f} (estimated at ${p[0]}/${p[1]} per 1M)"


def check_openai(c: OpenAIClient, cfg: dict, model: str | None) -> None:
    try:
        ids = sorted(m["id"] for m in c.get("/v1/models")["data"])
    except OpenRouterError as e:
        print("OpenAI: FAILED:", e)
        return
    skip = ("embedding", "audio", "image", "realtime", "tts", "transcribe", "whisper", "moderation", "dall", "search", "codex", "instruct")
    chat = [i for i in ids if i.startswith(("gpt-", "o1", "o3", "o4")) and not any(x in i for x in skip)]
    print(f"OpenAI key OK: {len(ids)} models visible. Chat-capable candidates:\n   " + "\n   ".join(chat))
    print("  text-embedding-3-small available:", "text-embedding-3-small" in ids)
    print("  Prices are NOT in the API: read them from OpenAI's pricing page and put them in configs/default.yaml.")
    if not model:
        print("  (pass --openai-model <id> to test structured output and logprobs)")
        return
    inp = prompts.PromptInput(qid="check", query="What is 2 + 2?", model="test-model")
    for kind, parse in (("stated", parse_stated), ("logprob", parse_logprob)):
        msgs = prompts.openai_messages(inp, kind, "qo", "v1")
        for temp, param in ((0.0, "max_tokens"), (None, "max_completion_tokens"), (0.0, "max_completion_tokens"), (None, "max_tokens")):
            try:
                resp = c.post(CHAT_PATH, chat_body(model, msgs, kind, temp, 60 if kind == "stated" else 1, param))
            except OpenRouterError as e:
                print(f"  {kind}: temperature={temp}, {param}: {str(e)[:170]}")
                continue
            tin, tout, _ = parse_usage(resp)
            print(f"  {kind}: OK with temperature={temp}, token param={param}; parsed p={parse(resp)}; tokens {tin}/{tout}; "
                  f"cost {estimate(cfg, tin, tout, 'openai_' + kind)}")
            break
        else:
            print(f"  {kind}: no working parameter combination found for {model}")


def check_openai_decisions(c: OpenAIClient, cfg: dict) -> None:
    d = cfg["routers"]["openai_decisions"]
    inp = prompts.PromptInput(qid="check", query="What is 2 + 2?")
    body = prompts.openai_decisions_request(inp, "qo", "v1", d["model"], ["test-model"], d.get("question_type", "choice"))
    try:
        r = c.post(d["path"], body)
    except OpenRouterError as e:
        print("OpenAI Decisions: FAILED:", str(e)[:300])
        return
    tin, tout, _ = parse_usage(r)
    usd = od_mod.estimate_cost(r, d["price_per_1m_input_usd"], d["price_per_1m_cached_input_usd"], d["price_per_1m_output_usd"])
    ans = od_mod.answers_by_name(r).get("m0")
    print(f"OpenAI Decisions: OK. model {r.get('model')}; tokens {tin}/{tout}; estimated cost ${usd:.8f}; P(yes) {od_mod.parse_answer(ans)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--openai-model")
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / "configs" / "default.yaml").read_text())
    keys = load_keys()
    for name, k in keys.items():
        print(f"{name}: {'set' if k else 'MISSING (add it to .env)'}")
    if keys["OPENROUTER_API_KEY"]:
        check_openrouter(OpenRouterClient(keys["OPENROUTER_API_KEY"], cfg["openrouter"]["base_url"], max_retries=2), cfg)
    if keys["OPENAI_API_KEY"]:
        oc = OpenAIClient(keys["OPENAI_API_KEY"], cfg["routers"]["openai"]["base_url"], max_retries=2)
        check_openai_decisions(oc, cfg)
        check_openai(oc, cfg, args.openai_model)


if __name__ == "__main__":
    main()
