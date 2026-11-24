"""Export the data behind the web demo to demo/public/data.json (test split, L3 ladder, no API keys).

Scores are built with the analysis code itself (scripts/04_analyze.py: load_scores averages the three Luna chat
draws, build_tasks fits the dataset-ID control), so the demo uses exactly the numbers in the paper. Before writing,
the script recomputes within-rung AUROC (mean over rungs) from the exported, rounded scores for every router, mode and
group, and asserts it matches results/tables/main_L3.csv to 3 decimals.

Data safety: question text is exported only for the CURATED queries, and only from SimpleQA, MMLU-Pro, LiveCodeBench
and AIME (never GPQA or HLE). No model prediction or response text is exported at all (SimpleQA's prediction field
holds the grader's verdict).
"""
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import metrics as mt  # noqa: E402

# 8 curated test queries for "Watch a question climb": 6 hard (4 solvable on L3) and 2 regular, chosen where the
# routers' scores disagree. Correctness by rung (cheap, mid, strong) in the comments.
CURATED = [
    "SimpleQA:837",        # hard, solvable: wrong, right, right
    "MMLU-Pro:2547",       # hard, solvable: wrong, right, wrong
    "SimpleQA:3693",       # hard, solvable: wrong, wrong, right
    "LiveCodeBench:924",   # hard, solvable: wrong, right, right
    "SimpleQA:1141",       # hard, no rung right
    "AIME:18",             # hard, no rung right
    "SimpleQA:301",        # regular: right, wrong, wrong
    "MMLU-Pro:38",         # regular: right, right, right
]
TEXT_OK = {"SimpleQA", "MMLU-Pro", "LiveCodeBench", "AIME"}
ROUTERS = ["jev", "openai_decisions", "luna_stated", "trained", "dataset_id"]
ROUTER_NAMES = {"jev": "Jev", "openai_decisions": "Luna (Decisions)", "luna_stated": "Luna (chat)", "trained": "Trained", "dataset_id": "Dataset ID only"}
OUT = ROOT / "demo" / "public" / "data.json"


def load_analysis():
    spec = importlib.util.spec_from_file_location("analysis", ROOT / "scripts" / "04_analyze.py")
    an = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(an)
    return an


def main() -> None:
    an = load_analysis()
    q, o = an.load_inputs()
    scores = an.load_scores()
    ladders = json.loads((an.SCD / "inputs_ladders.json").read_text())
    an.build_tasks(q, o, scores, ladders)
    models = ladders["L3"]
    Dqo, Dqa = an.TASKS[("qo", "L3")], an.TASKS[("qa", "L3")]
    assert list(Dqo["qids"]) == list(Dqa["qids"])
    # the analysis evaluates each mode on its own valid test queries; check they are the same set here
    te_qo = (Dqo["split"] == "test") & Dqo["valid"]
    te_qa = (Dqa["split"] == "test") & Dqa["valid"]
    assert (te_qo == te_qa).all(), "query-only and query+answer test sets differ"
    idx = np.where(te_qo)[0]
    print(f"test queries: {len(idx)}")

    texts = pd.read_parquet(ROOT / "data/processed/queries.parquet").set_index("qid")["query"] if (ROOT / "data/processed/queries.parquet").exists() else None
    queries = []
    for i in idx:
        qid, ds = Dqo["qids"][i], Dqo["dataset"][i]
        rec = {"id": qid, "ds": ds, "hard": bool(Dqo["group"][i] == "hard"), "solv": bool(Dqo["solvable"][i]),
               "correct": [int(x) for x in Dqo["C"][i]], "cost": [round(float(x), 7) for x in Dqo["cost"][i]]}
        if qid in CURATED:
            assert ds in TEXT_OK, f"{qid}: question text from {ds} must not be shown"
            assert texts is not None, "data/processed/queries.parquet is needed to export curated question text"
            rec["text"] = str(texts[qid])
        queries.append(rec)
    missing = set(CURATED) - {r["id"] for r in queries}
    assert not missing, f"curated queries not in the test set: {missing}"

    sc, rc = {}, {}
    for r in ROUTERS:
        sc[r], rc[r] = {}, {}
        for mode, D in (("qo", Dqo), ("qa", Dqa)):
            sc[r][mode] = np.round(D["P"][r][idx], 6).tolist()
            rc[r][mode] = np.round(D["RC"][r][idx], 8).tolist()

    # ---- validation: within-rung AUROC from the exported (rounded) scores must match the paper's table
    main3 = pd.read_csv(ROOT / "results/tables/main_L3.csv")
    grp = np.array(["hard" if x["hard"] else "regular" for x in queries])
    C = np.array([x["correct"] for x in queries], float)
    paper = {}
    bad = []
    for r in ROUTERS:
        paper[r] = {}
        for mode in ("qo", "qa"):
            paper[r][mode] = {}
            P = np.array(sc[r][mode], float)
            for g in ("hard", "regular"):
                m = grp == g
                ours = float(np.nanmean([mt.auroc(P[m, k], C[m, k]) for k in range(len(models))]))
                row = main3[(main3.variant == r) & (main3["mode"] == mode) & (main3.group == g) & (main3.metric == "auroc_within_rung_mean")]
                ref = float(row.value.iloc[0])
                paper[r][mode][g] = round(ref, 3)
                ok = round(ours, 3) == round(ref, 3)
                print(f"  {r:17s} {mode} {g:8s} exported {ours:.4f}  paper {ref:.4f}  {'ok' if ok else 'MISMATCH'}")
                if not ok:
                    bad.append((r, mode, g, ours, ref))
    if bad:
        sys.exit(f"AUROC validation FAILED for {len(bad)} cells: {bad}")
    print("AUROC validation passed: every router, mode and group matches the paper to 3 decimals")

    data = {"models": models, "routers": ROUTERS, "routerNames": ROUTER_NAMES, "curated": CURATED,
            "nTest": len(idx), "queries": queries, "scores": sc, "routerCost": rc, "paperWithinRung": paper}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, separators=(",", ":")))
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1024:.0f} KB)")
    # the paper PDF is served by the demo itself (the GitHub repo may be private), and the router palette is shared
    shutil.copyfile(ROOT / "paper" / "main.pdf", OUT.parent / "paper.pdf")
    colors = json.loads((ROOT / "demo" / "src" / "routerColors.json").read_text())
    (ROOT / "slides").mkdir(exist_ok=True)
    (ROOT / "slides" / "router_colors.json").write_text(json.dumps(colors, indent=2) + "\n")
    print("copied paper/main.pdf to demo/public/paper.pdf and wrote slides/router_colors.json")


if __name__ == "__main__":
    main()
