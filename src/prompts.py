"""All prompt and question templates, versioned, with leak guards (HLD 7.4, 8.1, 8.2).

Leak design, in two layers:
  1. Structural: builders accept only a `PromptInput` (qid, query, optional model name, prediction
     and answer tail). It has no field that could carry ground truth, score, n_correct, a difficulty
     tag or another model's correctness, and `PromptInput.from_row` copies a fixed whitelist of keys.
  2. Textual: every template is scanned for forbidden terms when rendered, so a careless edit such as
     "the gold answer is ..." fails loudly. The query and answer text themselves are data and are not scanned.
Template versions are part of the cache key; never edit a released version, add a new one.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

QUERY_CHARS = 8000          # configs/default.yaml truncation.query_chars
ANSWER_TAIL_CHARS = 6000    # configs/default.yaml truncation.answer_tail_chars
VERSIONS = ("v1", "v2", "v3")

FORBIDDEN_TEMPLATE_TERMS = (
    "ground_truth", "ground truth", "gold answer", "reference answer", "correct answer is",
    "n_correct", "unsolvable", "difficulty tag", "score:", "hard query", "regular query",
    "other models", "all models answered",
)
FORBIDDEN_ROW_KEYS = ("ground_truth", "score", "correct", "n_correct", "group", "split", "weight")


class LeakError(AssertionError):
    pass


@dataclass(frozen=True)
class PromptInput:
    qid: str
    query: str
    model: str | None = None            # candidate model's display name (query-only mode)
    prediction: str | None = None       # parsed answer (query+answer mode)
    raw_output_tail: str | None = None  # tail of the model's raw output (query+answer mode)

    @classmethod
    def from_row(cls, row: Mapping[str, Any], mode: str) -> "PromptInput":
        """Copy only whitelisted keys. Label-bearing keys may be present in the row; they are ignored."""
        if mode == "qo":
            return cls(qid=row["qid"], query=row["query"], model=row.get("model"))
        if mode == "qa":
            return cls(qid=row["qid"], query=row["query"], model=row.get("model"),
                       prediction=row["prediction"], raw_output_tail=row["raw_output_tail"])
        raise ValueError("mode must be 'qo' or 'qa'")


def assert_template_clean(template: str) -> None:
    low = template.lower()
    bad = [t for t in FORBIDDEN_TEMPLATE_TERMS if t in low]
    if bad:
        raise LeakError(f"template contains forbidden term(s) {bad}: {template[:80]!r}")


def assert_row_has_no_labels_in(inp: PromptInput) -> None:
    """PromptInput cannot hold label keys; this guards against someone subclassing or monkeypatching."""
    extra = [k for k in vars(inp) if k in FORBIDDEN_ROW_KEYS]
    if extra:
        raise LeakError(f"PromptInput carries forbidden field(s): {extra}")


def truncate_query(query: str, limit: int = QUERY_CHARS) -> tuple[str, bool]:
    return (query, False) if len(query) <= limit else (query[:limit], True)


def answer_block(inp: PromptInput, tail_chars: int = ANSWER_TAIL_CHARS) -> tuple[str, bool]:
    """Parsed prediction plus the tail of the raw output (reasoning models put the final answer at the end)."""
    tail = inp.raw_output_tail or ""
    truncated = len(tail) > tail_chars
    tail = tail[-tail_chars:] if truncated else tail
    parsed = (inp.prediction or "").strip()
    head = f"Final answer (parsed): {parsed}\n\n" if parsed else ""   # omitted when empty (parse failure, or blanked as a grader verdict)
    return f"{head}End of the model's response:\n{tail}", truncated


def render_state(inp: PromptInput, mode: str) -> tuple[str, dict]:
    """Text the router sees. Returns (text, {"query_truncated": bool, "answer_truncated": bool})."""
    assert_row_has_no_labels_in(inp)
    q, qt = truncate_query(inp.query)
    if mode == "qo":
        return q, {"query_truncated": qt, "answer_truncated": False}
    a, at = answer_block(inp)
    return f"Question:\n{q}\n\n{a}", {"query_truncated": qt, "answer_truncated": at}


# ----------------------------------------------------------------------------- Jev (R1)
JEV_YES_NO = {"yes": "The answer is correct.", "no": "The answer is not correct."}
JEV_QUESTIONS = {
    "qo": {   # one question per ladder model; {model} is the candidate's display name
        "v1": "Will {model} answer this question correctly?",
        "v2": "Is {model} likely to give a correct final answer to the question in the state?",
        "v3": "Given how hard this problem is, would {model} solve it correctly?",
    },
    "qa": {
        "v1": "Is this answer correct?",
        "v2": "Is the proposed final answer to the question correct?",
        "v3": "Does the response reach the right final answer to the question?",
    },
}


def jev_request(inp: PromptInput, mode: str, version: str, model_version: str,
                ladder_models: list[str] | None = None) -> dict:
    """Request body for POST /v1/systemone. qo: one question per ladder model, ids m0..m{K-1}. qa: one question 'q'."""
    state, _ = render_state(inp, mode)
    tmpl = JEV_QUESTIONS[mode][version]
    assert_template_clean(tmpl)
    if mode == "qo":
        if not ladder_models:
            raise ValueError("ladder_models required in query-only mode")
        questions = {f"m{i}": {"type": "choice", "instructions": tmpl.format(model=m), "criteria": dict(JEV_YES_NO)}
                     for i, m in enumerate(ladder_models)}
    else:
        questions = {"q": {"type": "choice", "instructions": tmpl, "criteria": dict(JEV_YES_NO)}}
    return {"state": state, "model": model_version, "questions": questions}


# ----------------------------------------------------------------------------- OpenAI Decisions (R7)
def openai_decisions_request(inp: PromptInput, mode: str, version: str, model: str,
                             ladder_models: list[str] | None = None, qtype: str = "choice") -> dict:
    """Body for POST /v1/decisions. Uses the SAME question texts as Jev (JEV_QUESTIONS) so the two routers differ
    only in the model. qtype "choice" (yes/no options, parity with Jev) or "predicate" (OpenAI's native probability).
    qo: one question per ladder model, names m0..m{K-1}. qa: one question named 'q'."""
    if qtype not in ("choice", "predicate"):
        raise ValueError("qtype must be 'choice' or 'predicate'")
    state, _ = render_state(inp, mode)
    tmpl = JEV_QUESTIONS[mode][version]
    assert_template_clean(tmpl)

    def question(name: str, instructions: str) -> dict:
        q = {"type": qtype, "name": name, "instructions": instructions}
        if qtype == "choice":
            q["choices"] = [{"value": k, "description": v} for k, v in JEV_YES_NO.items()]
        return q

    if mode == "qo":
        if not ladder_models:
            raise ValueError("ladder_models required in query-only mode")
        questions = [question(f"m{i}", tmpl.format(model=m)) for i, m in enumerate(ladder_models)]
    else:
        questions = [question("q", tmpl)]
    return {"model": model, "input": state, "questions": questions}


# ----------------------------------------------------------------------------- OpenAI LLM (R2, R3)
_SYS = "You are a careful evaluator. Answer exactly in the requested format."
OPENAI_TEMPLATES = {
    ("stated", "qo"): {
        "v1": "Here is a question.\n\n{state}\n\nWhat is the probability, between 0 and 1, that {model} would answer it correctly?",
        "v2": "Estimate how likely the model {model} is to get the following question right. Give a probability between 0 and 1.\n\n{state}",
        "v3": "Consider this problem and the capabilities of {model}. Output the probability (0 to 1) that its final answer would be correct.\n\n{state}",
    },
    ("stated", "qa"): {
        "v1": "Here is a question and a proposed answer.\n\n{state}\n\nWhat is the probability, between 0 and 1, that the proposed answer is correct?",
        "v2": "Judge the following response. Give the probability between 0 and 1 that its final answer is right.\n\n{state}",
        "v3": "Review this question and response, then output the probability (0 to 1) that the final answer is correct.\n\n{state}",
    },
    ("logprob", "qo"): {
        "v1": "Here is a question.\n\n{state}\n\nWill {model} answer it correctly? Reply with only Yes or No.",
        "v2": "Is {model} likely to get the following question right? Reply with only Yes or No.\n\n{state}",
        "v3": "Consider this problem and the capabilities of {model}. Would its final answer be correct? Reply with only Yes or No.\n\n{state}",
    },
    ("logprob", "qa"): {
        "v1": "Here is a question and a proposed answer.\n\n{state}\n\nIs the proposed answer correct? Reply with only Yes or No.",
        "v2": "Judge the following response. Is its final answer right? Reply with only Yes or No.\n\n{state}",
        "v3": "Review this question and response. Is the final answer correct? Reply with only Yes or No.\n\n{state}",
    },
}
STRICT_SUFFIX = "\n\nIMPORTANT: respond with the required format only, nothing else."
P_SCHEMA = {"name": "confidence", "strict": True,
            "schema": {"type": "object", "properties": {"p_correct": {"type": "number"}},
                       "required": ["p_correct"], "additionalProperties": False}}


def openai_messages(inp: PromptInput, kind: str, mode: str, version: str, strict: bool = False) -> list[dict]:
    """Chat messages for R2 (kind='stated') or R3 (kind='logprob'). `strict` is the one-shot retry wording."""
    tmpl = OPENAI_TEMPLATES[(kind, mode)][version]
    assert_template_clean(tmpl)
    state, _ = render_state(inp, mode)
    if mode == "qo" and not inp.model:
        raise ValueError("model name required in query-only mode")
    user = tmpl.format(state=state, model=inp.model or "")
    return [{"role": "system", "content": _SYS}, {"role": "user", "content": user + (STRICT_SUFFIX if strict else "")}]


def all_templates() -> list[str]:
    """Every template string, for the leak scan in tests."""
    out = [t for m in JEV_QUESTIONS.values() for t in m.values()]
    out += [t for d in OPENAI_TEMPLATES.values() for t in d.values()]
    return out + [_SYS, STRICT_SUFFIX] + list(JEV_YES_NO.values())
