import pytest

from src import prompts as P

LABELS = {"ground_truth": "GT_SENTINEL_91", "score": "SCORE_SENTINEL_92", "correct": "CORRECT_SENTINEL_93",
          "n_correct": "NCORR_SENTINEL_94", "group": "GROUP_SENTINEL_95", "split": "SPLIT_SENTINEL_96", "weight": "W_SENTINEL_97"}
ROW = {"qid": "X:1", "query": "What is the capital of France?", "model": "GPT-5-chat",
       "prediction": "Paris", "raw_output_tail": "...so the answer is Paris.", **LABELS}


def test_every_template_is_clean():
    for t in P.all_templates():
        P.assert_template_clean(t)


@pytest.mark.parametrize("bad", ["The ground truth is hidden", "reference answer: x", "n_correct=3", "this is a hard query",
                                 "score: 1.0", "what other models said"])
def test_scan_catches_forbidden_terms(bad):
    with pytest.raises(P.LeakError):
        P.assert_template_clean(bad)


@pytest.mark.parametrize("mode", ["qo", "qa"])
def test_label_fields_never_reach_any_prompt(mode):
    inp = P.PromptInput.from_row(ROW, mode)
    blobs = []
    for v in P.VERSIONS:
        blobs.append(str(P.jev_request(inp, mode, v, "jev-1.13.0", ["a", "b", "c"])))
        for kind in ("stated", "logprob"):
            blobs += [m["content"] for m in P.openai_messages(inp, kind, mode, v)]
            blobs += [m["content"] for m in P.openai_messages(inp, kind, mode, v, strict=True)]
    text = "\n".join(blobs)
    for sentinel in LABELS.values():
        assert sentinel not in text
    for key in P.FORBIDDEN_ROW_KEYS:
        assert not hasattr(inp, key)


def test_query_only_prompt_has_no_answer():
    inp = P.PromptInput.from_row(ROW, "qo")
    assert inp.prediction is None and inp.raw_output_tail is None
    text = str(P.jev_request(inp, "qo", "v1", "jev-1.13.0", ["a"])) + P.openai_messages(inp, "stated", "qo", "v1")[1]["content"]
    assert "Paris" not in text.replace("capital of France", "")  # the answer text is not in a query-only prompt


def test_truncation_rules():
    q, t = P.truncate_query("x" * 9000)
    assert len(q) == 8000 and t
    assert P.truncate_query("short") == ("short", False)
    inp = P.PromptInput("X:1", "q", None, "ANS", "a" * 7000 + "THE_END")
    block, truncated = P.answer_block(inp)
    assert truncated and block.endswith("THE_END") and "ANS" in block
    assert block.count("a") <= 6000          # tail keeps the end of the reasoning, where the final answer sits


def test_state_contract():
    qo, _ = P.render_state(P.PromptInput("X:1", "the question"), "qo")
    assert qo == "the question"                                  # HLD 8.1: query-only state is the query text
    qa, flags = P.render_state(P.PromptInput("X:1", "the question", None, "42", "tail text"), "qa")
    assert "the question" in qa and "42" in qa and "tail text" in qa and flags == {"query_truncated": False, "answer_truncated": False}


def test_jev_request_shape():
    qo = P.jev_request(P.PromptInput("X:1", "q"), "qo", "v1", "jev-1.13.0", ["A", "B", "C"])
    assert qo["model"] == "jev-1.13.0" and list(qo["questions"]) == ["m0", "m1", "m2"]
    assert "B" in qo["questions"]["m1"]["instructions"] and qo["questions"]["m0"]["type"] == "choice"
    assert set(qo["questions"]["m0"]["criteria"]) == {"yes", "no"}
    qa = P.jev_request(P.PromptInput("X:1", "q", None, "a", "t"), "qa", "v2", "jev-1.13.0")
    assert list(qa["questions"]) == ["q"]
    with pytest.raises(ValueError):
        P.jev_request(P.PromptInput("X:1", "q"), "qo", "v1", "jev-1.13.0")


def test_openai_qo_requires_model_name():
    with pytest.raises(ValueError):
        P.openai_messages(P.PromptInput("X:1", "q"), "stated", "qo", "v1")


def test_empty_prediction_line_is_omitted():
    state, _ = P.render_state(P.PromptInput("X:1", "q", None, "", "the model said Paris"), "qa")
    assert "Final answer (parsed)" not in state and "the model said Paris" in state
    state2, _ = P.render_state(P.PromptInput("X:1", "q", None, "B", "tail"), "qa")
    assert "Final answer (parsed): B" in state2
    state3, _ = P.render_state(P.PromptInput("X:1", "q", None, None, "tail"), "qa")
    assert "Final answer (parsed)" not in state3
