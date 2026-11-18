import csv
import json
import math

import httpx
import numpy as np
import pandas as pd
import pytest

from src import prompts as P
from src.cache import BudgetExceeded, JsonlCache, SpendTracker
from src.scorers import base
from src.scorers import openai_decisions as od
from src.scorers.openrouter import OpenAIClient

QUERIES = pd.DataFrame({"qid": ["D:1", "D:2"], "query": ["What is 1+1?", "Capital of France?"],
                        "group": ["hard", "regular"], "split": ["test", "test"], "ground_truth": ["GT_SENTINEL", "GT_SENTINEL"]})
LADDER = ["cheap", "mid", "strong"]
PAIRS = pd.DataFrame({"qid": ["D:1", "D:1", "D:2"], "model": ["cheap", "strong", "mid"], "query": ["q1", "q1", "q2"],
                      "prediction": ["2", "2", "Paris"], "raw_output_tail": ["t1", "t1b", "t2"], "correct": [1, 0, 1]})


def reply(body, yes=0.8, usage=None, refuse=()):
    answers = []
    for q in body["questions"]:
        if q["name"] in refuse:
            answers.append({"type": "refusal", "name": q["name"]})
        elif q["type"] == "predicate":
            answers.append({"type": "predicate", "name": q["name"], "probability": yes})
        else:
            answers.append({"type": "choice", "name": q["name"], "choice": "yes", "confidence": 0.5,
                            "probabilities": [{"value": "yes", "probability": yes}, {"value": "no", "probability": round(1 - yes, 6)}]})
    return {"model": "gpt-6-luna", "answers": answers,
            "usage": usage or {"input_tokens": 500, "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                               "output_tokens": 0, "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 500}}


def make(handler, tmp_path, spend=None, **kw):
    client = OpenAIClient("KEY", client=httpx.Client(transport=httpx.MockTransport(handler)), sleep=lambda s: None)
    cache = JsonlCache(tmp_path / "od.jsonl")
    return od.OpenAIDecisionsScorer(client, "gpt-6-luna", cache, spend, workers=2, **kw), cache


# ----------------------------------------------------------------------------- request builder
def test_request_shape_choice_and_predicate_and_parity_with_jev():
    inp = P.PromptInput("X:1", "the question")
    qo = P.openai_decisions_request(inp, "qo", "v1", "gpt-6-luna", ["A", "B", "C"])
    assert qo["model"] == "gpt-6-luna" and qo["input"] == "the question" and [q["name"] for q in qo["questions"]] == ["m0", "m1", "m2"]
    q0 = qo["questions"][0]
    assert q0["type"] == "choice" and q0["choices"] == [{"value": "yes", "description": "The answer is correct."},
                                                         {"value": "no", "description": "The answer is not correct."}]
    jev = P.jev_request(inp, "qo", "v1", "typesafe/jev-1.13", ["A", "B", "C"])
    for i, q in enumerate(qo["questions"]):                         # identical instruction text: the models are the only difference
        assert q["instructions"] == jev["questions"][f"m{i}"]["instructions"]
    pred = P.openai_decisions_request(inp, "qo", "v1", "gpt-6-luna", ["A"], qtype="predicate")
    assert pred["questions"][0]["type"] == "predicate" and "choices" not in pred["questions"][0]
    qa = P.openai_decisions_request(P.PromptInput("X:1", "q", None, "42", "tail"), "qa", "v2", "gpt-6-luna")
    assert [q["name"] for q in qa["questions"]] == ["q"] and "42" in qa["input"] and "tail" in qa["input"]
    with pytest.raises(ValueError):
        P.openai_decisions_request(inp, "qo", "v1", "gpt-6-luna")                 # ladder required
    with pytest.raises(ValueError):
        P.openai_decisions_request(inp, "qo", "v1", "gpt-6-luna", ["A"], qtype="score")


def test_no_label_leakage_into_decisions_requests():
    row = {"qid": "X:1", "query": "q", "model": "A", "prediction": "p", "raw_output_tail": "t",
           "ground_truth": "GT_SENTINEL_1", "score": "SCORE_SENTINEL_2", "correct": "C_SENTINEL_3", "group": "G_SENTINEL_4"}
    for mode in ("qo", "qa"):
        for qtype in ("choice", "predicate"):
            for v in P.VERSIONS:
                b = P.openai_decisions_request(P.PromptInput.from_row(row, mode), mode, v, "gpt-6-luna", ["A", "B"], qtype)
                text = json.dumps(b)
                for s in ("GT_SENTINEL_1", "SCORE_SENTINEL_2", "C_SENTINEL_3", "G_SENTINEL_4"):
                    assert s not in text


# ----------------------------------------------------------------------------- parsing and cost
def test_parse_answer_variants():
    assert od.parse_answer({"type": "predicate", "name": "q", "probability": 0.84}) == pytest.approx(0.84)
    assert od.parse_answer({"type": "choice", "probabilities": [{"value": "Yes", "probability": 0.57}, {"value": "no", "probability": 0.43}]}) == pytest.approx(0.57)
    assert 0 < od.parse_answer({"type": "predicate", "probability": 1.0}) < 1
    for bad in ({"type": "refusal", "name": "q"}, None, {"type": "choice", "probabilities": [{"value": "maybe", "probability": 1}]}, {}):
        assert math.isnan(od.parse_answer(bad))


def test_estimate_cost_applies_cached_discount_and_no_output_charge():
    resp = {"usage": {"input_tokens": 1000, "input_tokens_details": {"cached_tokens": 400}, "output_tokens": 0}}
    assert od.estimate_cost(resp, 0.10, 0.01) == pytest.approx((600 * 0.10 + 400 * 0.01) / 1e6)
    assert od.estimate_cost({"usage": {"input_tokens": 231, "output_tokens": 0}}, 0.10, 0.01) == pytest.approx(231 * 0.10 / 1e6)
    assert od.estimate_cost({}, 0.10, 0.01) == 0.0


# ----------------------------------------------------------------------------- scorer
def test_qo_one_call_per_query_cost_on_rung_one_estimated_and_cached(tmp_path):
    seen = []

    def handler(req):
        body = json.loads(req.content); seen.append((req.url.path, req.headers["authorization"], body))
        return httpx.Response(200, json=reply(body, usage={"input_tokens": 1000, "input_tokens_details": {"cached_tokens": 400},
                                                           "output_tokens": 0}))

    spend = SpendTracker(cap_usd=1.0, csv_path=tmp_path / "spend.csv")
    sc, _ = make(handler, tmp_path, spend)
    out = sc.score_qo(QUERIES, LADDER, "L3")
    path, auth, body = seen[0]
    assert path == "/v1/decisions" and auth == "Bearer KEY" and len(seen) == 2 and len(out) == 6
    assert "GT_SENTINEL" not in json.dumps(body) and "hard" not in json.dumps(body)
    assert np.allclose(out["p"], 0.8) and out["router"].iloc[0] == "openai_decisions" and out["variant"].iloc[0] == "v1"
    base.validate_scores(out)
    per_call = (600 * 0.10 + 400 * 0.01) / 1e6
    assert out[out.model == "cheap"]["cost_usd"].tolist() == pytest.approx([per_call, per_call]) and (out[out.model != "cheap"]["cost_usd"] == 0).all()
    assert spend.total == pytest.approx(2 * per_call) and spend.n_estimated == 2
    assert [r["source"] for r in csv.DictReader((tmp_path / "spend.csv").open())] == ["estimated", "estimated"]
    out2 = sc.score_qo(QUERIES, LADDER, "L3")                                       # all cache hits: no HTTP, no new spend, same costs
    assert len(seen) == 2 and spend.total == pytest.approx(2 * per_call) and out2["cost_usd"].tolist() == out["cost_usd"].tolist()
    assert sc.served_models == {"gpt-6-luna"}


def test_qa_per_pair_and_filter_and_predicate_variant(tmp_path):
    bodies = []
    sc, _ = make(lambda r: (bodies.append(json.loads(r.content)), httpx.Response(200, json=reply(bodies[-1], 0.3)))[1],
                 tmp_path, qtype="predicate")
    out = sc.score_qa(PAIRS, ["cheap", "strong"], "L2")
    assert len(bodies) == 2 and len(out) == 2 and set(out["model"]) == {"cheap", "strong"} and np.allclose(out["p"], 0.3)
    assert out["variant"].iloc[0] == "v1-predicate" and bodies[0]["questions"][0]["type"] == "predicate"
    assert (out["cost_usd"] > 0).all()


def test_refusal_is_nan_for_that_question_only(tmp_path):
    sc, _ = make(lambda r: httpx.Response(200, json=reply(json.loads(r.content), 0.7, refuse={"m1"})), tmp_path)
    out = sc.score_qo(QUERIES.iloc[:1], LADDER, "L3")
    assert out["p"].isna().tolist() == [False, True, False]


def test_choice_and_predicate_calls_are_cached_separately(tmp_path):
    n = []
    handler = lambda r: (n.append(1), httpx.Response(200, json=reply(json.loads(r.content))))[1]
    cache = JsonlCache(tmp_path / "shared.jsonl")
    client = OpenAIClient("K", client=httpx.Client(transport=httpx.MockTransport(handler)), sleep=lambda s: None)
    a = od.OpenAIDecisionsScorer(client, "gpt-6-luna", cache, qtype="choice", workers=1)
    b = od.OpenAIDecisionsScorer(client, "gpt-6-luna", cache, qtype="predicate", workers=1)
    a.score_qo(QUERIES.iloc[:1], LADDER, "L3"); b.score_qo(QUERIES.iloc[:1], LADDER, "L3")
    assert len(n) == 2 and len(cache) == 2


def test_paid_response_is_cached_before_cap_trips_and_untracked_is_refused(tmp_path):
    sc, cache = make(lambda r: httpx.Response(200, json=reply(json.loads(r.content))), tmp_path, SpendTracker(cap_usd=1e-12))
    with pytest.raises(BudgetExceeded):
        sc.score_qo(QUERIES.iloc[:1], LADDER, "L3")
    assert len(cache) == 1
    # a response with no usage at all would be booked as $0: halt instead, and do not cache it
    from src.scorers.openrouter import OpenRouterError
    sc2, cache2 = make(lambda r: httpx.Response(200, json={"answers": []}), tmp_path / "x", SpendTracker(cap_usd=1.0))
    with pytest.raises(OpenRouterError, match="no usage"):
        sc2.score_qo(QUERIES.iloc[:1], LADDER, "L3")
    assert len(cache2) == 0


def test_repeat_bypasses_cache_to_get_independent_draws(tmp_path):
    n = []
    sc, cache = make(lambda r: (n.append(1), httpx.Response(200, json=reply(json.loads(r.content))))[1], tmp_path)
    sc.score_qo(QUERIES.iloc[:1], LADDER, "L3"); sc.score_qo(QUERIES.iloc[:1], LADDER, "L3")
    assert len(n) == 1                                         # same request, cached
    sc.repeat = 1; sc.score_qo(QUERIES.iloc[:1], LADDER, "L3"); sc.score_qo(QUERIES.iloc[:1], LADDER, "L3")
    assert len(n) == 2 and len(cache) == 2                     # repeat 1 is a new draw, itself cached
