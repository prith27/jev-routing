import json
import math

import httpx
import numpy as np
import pandas as pd
import pytest

from src.cache import BudgetExceeded, JsonlCache, SpendTracker
from src.scorers import base, jev, openai_llm, trained
from src.cache import prices_from_config
from src.scorers.openrouter import ApiClient, OpenAIClient, OpenRouterClient, OpenRouterError, parse_usage

QUERIES = pd.DataFrame({"qid": ["D:1", "D:2"], "query": ["What is 1+1?", "Name the capital of France."],
                        "group": ["hard", "regular"], "split": ["test", "test"]})   # label columns must be ignored
LADDER = ["cheap", "mid", "strong"]
PAIRS = pd.DataFrame({"qid": ["D:1", "D:1", "D:2"], "model": ["cheap", "strong", "mid"], "query": ["q1", "q1", "q2"],
                      "prediction": ["2", "2", "Paris"], "raw_output_tail": ["t1", "t1b", "t2"], "correct": [1, 0, 1]})


def or_client(handler, **kw):
    return OpenRouterClient("KEY", client=httpx.Client(transport=httpx.MockTransport(handler)), sleep=lambda s: None, **kw)


def oa_client(handler, **kw):
    return OpenAIClient("KEY", client=httpx.Client(transport=httpx.MockTransport(handler)), sleep=lambda s: None, **kw)


def jev_reply(body, yes=0.8, cost=0.00002):
    answers = {qid: {"type": "choice", "choice": "yes", "confidence": 0.9, "probabilities": {"yes": yes, "no": 1 - yes}}
               for qid in body["questions"]}
    return {"id": "gen-1", "model": "typesafe/jev-1.13-20260917", "provider": "TypeSafe", "answers": answers,
            "usage": {"input_tokens": 100, "output_tokens": 0, "cost": cost}}


def make_jev(handler, tmp_path, spend=None, **kw):
    cache = JsonlCache(tmp_path / "jev.jsonl")
    return jev.JevScorer(or_client(handler), "typesafe/jev-1.13", cache, spend, workers=2, **kw), cache


# ----------------------------------------------------------------------------- base
def test_make_rows_validate_and_cost_matrix():
    df = base.make_rows("r", "qo", "L3", "v1", ["a", "b"], ["m1", "m2", "m3"], np.full((2, 3), 0.5),
                        np.array([[0.1, 0, 0], [0.2, 0, 0]]))
    base.validate_scores(df)
    assert len(df) == 6 and list(df.columns) == base.SCORE_COLUMNS and "cost_usd" in df.columns
    assert base.to_matrix(df, ["b", "a"], ["m3", "m1"]).shape == (2, 2)
    assert base.to_cost_matrix(df, ["a", "b"], ["m1", "m2", "m3"])[:, 0].tolist() == [0.1, 0.2]
    bad = df.copy(); bad.loc[0, "p"] = 1.0
    with pytest.raises(ValueError):
        base.validate_scores(bad)
    neg = df.copy(); neg.loc[0, "cost_usd"] = -1
    with pytest.raises(ValueError):
        base.validate_scores(neg)
    with pytest.raises(ValueError):
        base.validate_scores(pd.concat([df, df.iloc[:1]]))
    assert math.isnan(base.clip_p(float("nan"))) and 0 < base.clip_p(0.0) < 1 and base.clip_p(1.0) < 1


def test_load_keys_reads_both_keys_and_ignores_others(tmp_path, monkeypatch):
    for k in ("OPENROUTER_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    env = tmp_path / ".env"; env.write_text("OPENROUTER_API_KEY=abc\nJEV_API_KEY=old\n")
    assert base.load_keys(env) == {"OPENROUTER_API_KEY": "abc", "OPENAI_API_KEY": ""}
    env.write_text("OPENROUTER_API_KEY=abc\nOPENAI_API_KEY=sk-x\n")
    assert base.load_keys(env)["OPENAI_API_KEY"] == "sk-x"


def test_prices_from_config_skips_tbd():
    cfg = {"routers": {"jev": {"price_per_1m_input_usd": 0.042},
                       "openai": {"price_per_1m_input_usd": "TBD", "price_per_1m_output_usd": "TBD", "embedding_price_per_1m_usd": 0.02}}}
    assert prices_from_config(cfg) == {"jev": (0.042, 0.0), "openai_embedding": (0.02, 0.0)}     # TBD omitted, never $0
    cfg["routers"]["openai"].update({"price_per_1m_input_usd": 0.4, "price_per_1m_output_usd": 1.6})
    p = prices_from_config(cfg)
    assert p["luna_stated"] == (0.4, 1.6) and "openai_logprob" not in p and "openai_stated" not in p


def test_client_classes_default_urls_and_key_names():
    assert OpenAIClient("k").base_url == "https://api.openai.com" and OpenRouterClient("k").base_url == "https://openrouter.ai/api"
    with pytest.raises(OpenRouterError, match="OPENAI_API_KEY"):
        OpenAIClient("")
    assert isinstance(OpenAIClient("k"), ApiClient) and not hasattr(OpenAIClient("k"), "key_usage")


# ----------------------------------------------------------------------------- OpenRouter client
def test_client_requires_key():
    with pytest.raises(OpenRouterError):
        OpenRouterClient("")


def test_parse_usage_both_shapes():
    assert parse_usage({"usage": {"input_tokens": 5, "output_tokens": 2, "cost": 0.1}}) == (5, 2, 0.1)
    assert parse_usage({"usage": {"prompt_tokens": 7, "completion_tokens": 3, "cost": 0.0}}) == (7, 3, 0.0)
    assert parse_usage({"usage": {"prompt_tokens": 7}}) == (7, 0, None)
    assert parse_usage({}) == (0, 0, None)


def test_client_retries_with_retry_after_and_stops_on_hard_errors():
    calls, sleeps = [], []

    def handler(req):
        calls.append(1)
        return httpx.Response(429, headers={"retry-after": "7"}, json={}) if len(calls) < 3 else httpx.Response(200, json={"ok": 1})

    c = or_client(handler); c._sleep = sleeps.append
    assert c.post("/x", {}) == {"ok": 1} and len(calls) == 3 and max(sleeps) >= 7
    for status in (400, 401, 402):                                  # not retried
        n = []
        c2 = or_client(lambda r, s=status: (n.append(1), httpx.Response(s, json={"error": "no"}))[1])
        with pytest.raises(OpenRouterError, match=str(status)):
            c2.post("/x", {})
        assert len(n) == 1
    with pytest.raises(OpenRouterError, match="3 attempts"):
        or_client(lambda r: httpx.Response(503), max_retries=2).post("/x", {})


def test_client_sends_bearer_and_key_usage():
    seen = {}

    def handler(req):
        seen["auth"], seen["path"] = req.headers["authorization"], req.url.path
        return httpx.Response(200, json={"data": {"usage": 1.25, "limit": None}})

    c = or_client(handler)
    assert c.key_usage() == 1.25 and seen == {"auth": "Bearer KEY", "path": "/api/v1/key"}


# ----------------------------------------------------------------------------- Jev
def test_jev_rejects_floating_aliases(tmp_path):
    for m in ("~typesafe/jev-latest", "typesafe/jev-latest", "typesafe/jev", "jev-latest"):
        with pytest.raises(ValueError):
            jev.JevScorer(or_client(lambda r: httpx.Response(200)), m, JsonlCache(tmp_path / "c.jsonl"))
    jev.JevScorer(or_client(lambda r: httpx.Response(200)), "typesafe/jev-1.14", JsonlCache(tmp_path / "c.jsonl"))


def test_jev_qo_one_call_per_query_cost_on_rung_one_and_cache_replays_cost(tmp_path):
    seen = []

    def handler(req):
        body = json.loads(req.content); seen.append((req.url.path, body))
        return httpx.Response(200, json=jev_reply(body))

    spend = SpendTracker(cap_usd=1.0, csv_path=tmp_path / "spend.csv")
    sc, _ = make_jev(handler, tmp_path, spend)
    out = sc.score_qo(QUERIES, LADDER, "L3")
    path, body = seen[0]
    assert path == "/api/alpha/decisions" and body["model"] == "typesafe/jev-1.13" and set(body["questions"]) == {"m0", "m1", "m2"}
    assert len(seen) == 2 and len(out) == 6 and np.allclose(out["p"], 0.8)
    assert "hard" not in json.dumps(body) and "group" not in json.dumps(body)       # label columns ignored
    base.validate_scores(out)
    # whole call cost on the first ladder model, zero on the others
    assert out.groupby("qid")["cost_usd"].apply(lambda s: s.iloc[0]).tolist() == [0.00002, 0.00002]
    assert (out[out.model != "cheap"]["cost_usd"] == 0).all()
    assert spend.total == pytest.approx(0.00004) and spend.n_estimated == 0
    assert sc.served_models == {"typesafe/jev-1.13-20260917"}
    # second run: all cache hits, no HTTP, no new spend, identical per-call costs replayed
    out2 = sc.score_qo(QUERIES, LADDER, "L3")
    assert len(seen) == 2 and spend.total == pytest.approx(0.00004)
    assert out2["cost_usd"].tolist() == out["cost_usd"].tolist()


def test_jev_qa_per_pair_cost_and_filter(tmp_path):
    sc, _ = make_jev(lambda r: httpx.Response(200, json=jev_reply(json.loads(r.content), 0.3, cost=0.5)), tmp_path)
    out = sc.score_qa(PAIRS, ["cheap", "strong"], "L2")
    assert len(out) == 2 and set(out["model"]) == {"cheap", "strong"} and np.allclose(out["p"], 0.3) and np.allclose(out["cost_usd"], 0.5)


def test_jev_refusal_and_malformed_are_nan(tmp_path):
    def handler(req):
        return httpx.Response(200, json={"answers": {"m0": {"type": "refusal"}, "m1": {"probabilities": {"maybe": 1.0}}}, "usage": {"cost": 0.1}})

    sc, _ = make_jev(handler, tmp_path)
    out = sc.score_qo(QUERIES.iloc[:1], LADDER, "L3")
    assert out["p"].isna().all()
    assert math.isnan(jev.parse_yes(None)) and jev.parse_yes({"probabilities": {"Yes": 0.25}}) == pytest.approx(0.25)


def test_jev_flags_long_context_requests(tmp_path):
    long_q = pd.DataFrame({"qid": ["D:9"], "query": ["x" * 7900]})
    sc, _ = make_jev(lambda r: httpx.Response(200, json=jev_reply(json.loads(r.content))), tmp_path)
    sc.score_qo(long_q, LADDER, "L3")
    assert sc.n_long_context == 0                                  # 8,000-char cap keeps normal requests well under 32 KB
    assert jev.request_bytes({"state": "é" * 20_000, "questions": {}}) > jev.LONG_CONTEXT_BYTES   # multibyte text can cross it


def test_jev_no_reported_cost_without_price_is_refused_not_lost(tmp_path):
    spend = SpendTracker(cap_usd=1.0)                              # no prices configured
    sc, cache = make_jev(lambda r: httpx.Response(200, json={"answers": {}, "usage": {"input_tokens": 5}}), tmp_path, spend)
    with pytest.raises(ValueError, match="untracked"):
        sc.score_qo(QUERIES.iloc[:1], LADDER, "L3")
    assert len(cache) == 0                                         # nothing cached, so nothing was silently accepted


def test_jev_cache_written_before_cap_trips(tmp_path):
    spend = SpendTracker(cap_usd=1e-9)
    sc, cache = make_jev(lambda r: httpx.Response(200, json=jev_reply(json.loads(r.content))), tmp_path, spend)
    with pytest.raises(BudgetExceeded):
        sc.score_qo(QUERIES.iloc[:1], LADDER, "L3")
    assert len(cache) == 1                                         # the paid response was kept, not thrown away


# ----------------------------------------------------------------------------- OpenAI via OpenRouter
def chat_reply(content=None, top=None, usage=(50, 5, 0.0004)):
    choice = {"message": {"role": "assistant", "content": content}}
    u = {"prompt_tokens": usage[0], "completion_tokens": usage[1]}
    if usage[2] is not None:
        u["cost"] = usage[2]                                   # OpenRouter reports cost; direct OpenAI does not
    if top is not None:
        choice["logprobs"] = {"content": [{"token": "Yes", "top_logprobs": [{"token": t, "logprob": lp} for t, lp in top]}]}
    return {"choices": [choice], "usage": u}


def test_parse_stated():
    assert openai_llm.parse_stated(chat_reply(json.dumps({"p_correct": 0.7}))) == pytest.approx(0.7)
    for bad in ("not json", json.dumps({"p_correct": 1.5}), json.dumps({"other": 0.5})):
        assert math.isnan(openai_llm.parse_stated(chat_reply(bad)))
    assert math.isnan(openai_llm.parse_stated({}))
    assert 0 < openai_llm.parse_stated(chat_reply(json.dumps({"p_correct": 1.0}))) < 1


def test_parse_logprob_normalizes_yes_vs_no():
    r = chat_reply(top=[("Yes", math.log(0.6)), ("No", math.log(0.2)), (" yes", math.log(0.1))])
    assert openai_llm.parse_logprob(r) == pytest.approx(0.75)
    assert math.isnan(openai_llm.parse_logprob(chat_reply(top=[("Yes", -0.1), ("Maybe", -3.0)])))
    assert math.isnan(openai_llm.parse_logprob(chat_reply("x")))


def test_chat_body_shapes():
    msgs = [{"role": "user", "content": "hi"}]
    s = openai_llm.chat_body("openai/m", msgs, "stated", 0.0, 50)
    assert s["temperature"] == 0.0 and s["max_tokens"] == 50 and s["response_format"]["json_schema"]["strict"] is True
    assert "provider" not in s                                   # direct OpenAI rejects OpenRouter-only fields
    l = openai_llm.chat_body("openai/m", msgs, "logprob", None, max_tokens_param="max_completion_tokens")
    assert "temperature" not in l and l["logprobs"] and l["max_completion_tokens"] == 1 and "provider" not in l
    r = openai_llm.chat_body("openai/m", msgs, "stated", via_openrouter=True)
    assert r["provider"] == {"require_parameters": True}
    with pytest.raises(ValueError):
        openai_llm.chat_body("openai/m", msgs, "other")


def make_openai(handler, tmp_path, kind="stated", spend=None, **kw):
    cache = JsonlCache(tmp_path / f"o_{kind}.jsonl")
    return openai_llm.OpenAIScorer(oa_client(handler), "gpt-x", cache, spend, kind=kind, workers=2, **kw), cache


def test_openai_qo_one_call_per_query_model_pair_cost_and_cache(tmp_path):   # cost reported (as via OpenRouter)
    bodies = []

    def handler(req):
        bodies.append((req.url.path, json.loads(req.content)))
        return httpx.Response(200, json=chat_reply(json.dumps({"p_correct": 0.4})))

    spend = SpendTracker(cap_usd=1.0, csv_path=tmp_path / "spend.csv")
    sc, _ = make_openai(handler, tmp_path, spend=spend)
    out = sc.score_qo(QUERIES, LADDER, "L3")
    assert bodies[0][0] == "/v1/chat/completions" and len(bodies) == 6 and len(out) == 6 and np.allclose(out["p"], 0.4)
    assert np.allclose(out["cost_usd"], 0.0004) and spend.total == pytest.approx(6 * 0.0004)
    assert "mid" in " ".join(m["content"] for _, b in bodies for m in b["messages"])
    base.validate_scores(out)
    out2 = sc.score_qo(QUERIES, LADDER, "L3")
    assert len(bodies) == 6 and spend.total == pytest.approx(6 * 0.0004) and np.allclose(out2["cost_usd"], 0.0004)


def test_openai_retry_on_unparseable_charges_both_calls_then_nan(tmp_path):
    bodies = []

    def handler(req):
        bodies.append(json.loads(req.content))
        return httpx.Response(200, json=chat_reply("garbage"))

    spend = SpendTracker(cap_usd=1.0)
    sc, _ = make_openai(handler, tmp_path, spend=spend)
    p, cost = sc.score_one({"qid": "D:1", "query": "q", "model": "cheap"}, "qo")
    assert math.isnan(p) and len(bodies) == 2 and cost == pytest.approx(0.0008) and spend.total == pytest.approx(0.0008)
    assert "IMPORTANT" not in bodies[0]["messages"][1]["content"] and "IMPORTANT" in bodies[1]["messages"][1]["content"]


def test_openai_logprob_qa(tmp_path):
    handler = lambda req: httpx.Response(200, json=chat_reply(top=[("Yes", math.log(0.9)), ("No", math.log(0.1))]))
    sc, _ = make_openai(handler, tmp_path, kind="logprob")
    out = sc.score_qa(PAIRS, LADDER, "L3")
    assert len(out) == 3 and np.allclose(out["p"], 0.9) and out["router"].iloc[0] == "openai_logprob"


def test_direct_openai_cost_is_estimated_from_tokens_and_logged_as_estimated(tmp_path):
    spend = SpendTracker(cap_usd=1.0, prices={"openai_stated": (1.0, 4.0)}, csv_path=tmp_path / "spend.csv")
    handler = lambda req: httpx.Response(200, json=chat_reply(json.dumps({"p_correct": 0.5}), usage=(1000, 10, None)))
    sc, _ = make_openai(handler, tmp_path, spend=spend)
    p, cost = sc.score_one({"qid": "D:1", "query": "q", "model": "cheap"}, "qo")
    assert cost == pytest.approx(1000 * 1.0 / 1e6 + 10 * 4.0 / 1e6) and spend.n_estimated == 1
    import csv as _csv
    assert [r["source"] for r in _csv.DictReader((tmp_path / "spend.csv").open())] == ["estimated"]


def test_direct_openai_without_a_price_is_refused_not_booked_as_free(tmp_path):
    spend = SpendTracker(cap_usd=1.0, prices=prices_from_config({"routers": {"jev": {}, "openai": {"price_per_1m_input_usd": "TBD"}}}))
    handler = lambda req: httpx.Response(200, json=chat_reply(json.dumps({"p_correct": 0.5}), usage=(1000, 10, None)))
    sc, cache = make_openai(handler, tmp_path, spend=spend)
    with pytest.raises(ValueError, match="untracked"):
        sc.score_one({"qid": "D:1", "query": "q", "model": "cheap"}, "qo")
    assert len(cache) == 0


def test_openai_via_openrouter_adds_routing_param(tmp_path):
    bodies = []
    cache = JsonlCache(tmp_path / "v.jsonl")
    handler = lambda req: (bodies.append(json.loads(req.content)), httpx.Response(200, json=chat_reply(json.dumps({"p_correct": 0.5}))))[1]
    sc = openai_llm.OpenAIScorer(or_client(handler), "openai/gpt-x", cache, kind="stated", via_openrouter=True)
    sc.score_one({"qid": "D:1", "query": "q", "model": "cheap"}, "qo")
    assert bodies[0]["provider"] == {"require_parameters": True}


# ----------------------------------------------------------------------------- trained
def test_embed_texts_caches_estimates_cost_and_books_spend(tmp_path):
    calls = []

    def handler(req):
        body = json.loads(req.content); calls.append((req.url.path, len(body["input"])))
        return httpx.Response(200, json={"data": [{"index": i, "embedding": [float(len(t)), 1.0]} for i, t in enumerate(body["input"])],
                                         "usage": {"prompt_tokens": 1_000_000 * len(body["input"]), "total_tokens": 1}})   # no cost: direct OpenAI

    cache = JsonlCache(tmp_path / "e.jsonl")
    spend = SpendTracker(100, prices={"openai_embedding": (0.02, 0.0)})
    X, cost = trained.embed_texts(["a", "bb", "ccc"], oa_client(handler), cache, spend=spend, batch_size=2)
    assert X.shape == (3, 2) and X[2, 0] == 3.0 and calls == [("/v1/embeddings", 2), ("/v1/embeddings", 1)]
    assert cost.sum() == pytest.approx(0.06) and cost[1] == pytest.approx(0.04 * 2 / 3)      # estimated, split by character share
    assert spend.total == pytest.approx(0.06) and spend.n_estimated == 2
    X2, cost2 = trained.embed_texts(["a", "bb", "dddd"], oa_client(handler), cache, spend=spend, batch_size=2)
    assert len(calls) == 3 and spend.total == pytest.approx(0.08) and cost2[0] == cost[0]     # cached texts replay their cost


def test_trained_learns_signal_handles_single_class_and_carries_costs():
    rng = np.random.default_rng(0)
    n, d = 600, 8
    X = rng.standard_normal((n, d))
    w = rng.standard_normal(d)
    Y = np.stack([(X @ w + 0.5 * rng.standard_normal(n) > 0).astype(float), np.zeros(n)], axis=1)   # model 2 never right
    split = np.array(["train"] * 300 + ["val"] * 120 + ["test"] * 180)
    P = trained.fit_predict({"good": X, "never": X}, Y, ["good", "never"], split)
    from src.metrics import auroc
    assert auroc(P[split == "test", 0], Y[split == "test", 0]) > 0.9
    assert np.allclose(P[:, 1], P[0, 1]) and P[0, 1] < 0.01
    costs = np.zeros((n, 2)); costs[:, 0] = 1e-6
    df = trained.score([f"q{i}" for i in range(n)], ["good", "never"], {"good": X, "never": X}, Y, split, "qo", "L2", costs=costs)
    base.validate_scores(df)
    assert base.to_cost_matrix(df, [f"q{i}" for i in range(n)], ["good", "never"])[:, 0].sum() == pytest.approx(n * 1e-6)


def test_score_costs_flow_into_the_simulator(tmp_path, make_ladder):
    """Jev QO (cost on rung 1) and an LLM-style per-rung cost both land in cascade.simulate's router_cost."""
    from src import cascade as cs
    P, C, cost = make_ladder(n=50, K=3, seed=1)
    qids = [f"q{i}" for i in range(50)]
    jev_like = base.make_rows("jev", "qo", "L3", "v1", qids, LADDER, P, np.column_stack([np.full(50, 0.002), np.zeros(50), np.zeros(50)]))
    llm_like = base.make_rows("llm", "qo", "L3", "v1", qids, LADDER, P, np.full((50, 3), 0.001))
    rj = cs.simulate(P, C, cost, "qo", [0.0, 1.01], router_cost=base.to_cost_matrix(jev_like, qids, LADDER))
    rl = cs.simulate(P, C, cost, "qo", [0.0, 1.01], router_cost=base.to_cost_matrix(llm_like, qids, LADDER))
    assert np.allclose(rj["router_cost"], 0.002)                       # one call, always paid, whichever rung accepts
    assert rl["router_cost"].tolist() == pytest.approx([0.001, 0.002])  # tau=0 scores rung 1 only; tau>1 scores rungs 1 and 2 (last never scored)


def test_every_scorer_halts_on_a_response_with_no_usage(tmp_path):
    no_usage = lambda r: httpx.Response(200, json={"answers": {}, "choices": [{"message": {"content": "{}"}}], "data": [{"index": 0, "embedding": [1.0]}]})
    sc, cache = make_jev(no_usage, tmp_path / "j")
    with pytest.raises(OpenRouterError, match="no usage"):
        sc.score_qo(QUERIES.iloc[:1], LADDER, "L3")
    so, c2 = make_openai(no_usage, tmp_path / "o")
    with pytest.raises(OpenRouterError, match="no usage"):
        so.score_one({"qid": "D:1", "query": "q", "model": "cheap"}, "qo")
    with pytest.raises(OpenRouterError, match="no usage"):
        trained.embed_texts(["a"], oa_client(no_usage), JsonlCache(tmp_path / "e.jsonl"))
    assert len(cache) == len(c2) == 0


def test_jev_repeat_bypasses_cache_to_get_independent_draws(tmp_path):
    n = []
    sc, cache = make_jev(lambda r: (n.append(1), httpx.Response(200, json=jev_reply(json.loads(r.content))))[1], tmp_path)
    sc.score_qo(QUERIES.iloc[:1], LADDER, "L3"); sc.score_qo(QUERIES.iloc[:1], LADDER, "L3")
    assert len(n) == 1
    sc.repeat = 2; sc.score_qo(QUERIES.iloc[:1], LADDER, "L3")
    assert len(n) == 2 and len(cache) == 2


def test_chat_scorer_passes_reasoning_params_and_no_temperature(tmp_path):
    bodies = []
    cache = JsonlCache(tmp_path / "l.jsonl")
    handler = lambda req: (bodies.append(json.loads(req.content)), httpx.Response(200, json=chat_reply(json.dumps({"p_correct": 0.6}), usage=(100, 300, None))))[1]
    spend = SpendTracker(1.0, prices={"luna_stated": (0.10, 0.50)})
    sc = openai_llm.OpenAIScorer(oa_client(handler), "gpt-6-luna", cache, spend, kind="stated", temperature=None, workers=1,
                                 max_tokens_param="max_completion_tokens", max_tokens=1000, extra_body={"reasoning_effort": "low"}, router="luna_stated")
    p, cost = sc.score_one({"qid": "D:1", "query": "q", "model": "cheap"}, "qo")
    b = bodies[0]
    assert b["reasoning_effort"] == "low" and b["max_completion_tokens"] == 1000 and "temperature" not in b and "max_tokens" not in b
    assert p == pytest.approx(0.6) and cost == pytest.approx((100 * 0.10 + 300 * 0.50) / 1e6)       # hidden reasoning tokens are billed as output


def test_output_limit_400_is_cached_as_nan_not_fatal_and_retry_gets_a_bigger_budget(tmp_path):
    bodies = []

    def handler(req):
        b = json.loads(req.content); bodies.append(b)
        return httpx.Response(400, json={"error": {"message": "Could not finish the message because max_tokens or model output limit was reached."}})

    sc, cache = make_openai(handler, tmp_path, max_tokens=1000)
    p, cost = sc.score_one({"qid": "D:1", "query": "q", "model": "cheap"}, "qo")
    assert math.isnan(p) and cost == 0.0 and sc.n_truncated == 2 and len(bodies) == 2
    assert bodies[0]["max_tokens"] == 1000 and bodies[1]["max_tokens"] == 2000
    sc.score_one({"qid": "D:1", "query": "q", "model": "cheap"}, "qo")
    assert len(bodies) == 2                                           # cached: never re-asked
    # other 400s are still fatal
    sc2, _ = make_openai(lambda r: httpx.Response(400, json={"error": {"message": "bad request"}}), tmp_path / "z")
    with pytest.raises(OpenRouterError):
        sc2.score_one({"qid": "D:1", "query": "q", "model": "cheap"}, "qo")
