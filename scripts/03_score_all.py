"""Full scoring run: R1 Jev, R2 gpt-6-luna chat (stated probability), R7 OpenAI Decisions (gpt-6-luna)
on all 2,000 sampled queries. L3: all three routers; L13: Jev and R7 only (the Luna chat router is L3-only). Resumable: every response is cached in cache/,
so a rerun re-serves finished calls for free. Phrasing per router and mode comes from the pilot (config
`prompt_variant`). R4 (trained) and R5 (flat) are not API-scored here.

Stages, in HLD cut order (the last is the first to cut): l3, l13qo, l13qa.
  python scripts/03_score_all.py                       # all stages
  python scripts/03_score_all.py --stages l3           # just L3

Writes results/scores/scores_<ladder>_<mode>.parquet per stage, merges them into results/scores/scores.parquet,
and records results/tables/nan_rates.csv. Spend goes to results/tables/spend.csv (provider-reported for Jev,
estimated for OpenAI) and the run halts at the config cap.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import yaml

from src.cache import JsonlCache, SpendTracker, prices_from_config
from src.scorers import base
from src.scorers.jev import JevScorer
from src.scorers.openai_decisions import OpenAIDecisionsScorer
from src.scorers.openai_llm import OpenAIScorer
from src.scorers.openrouter import OpenAIClient, OpenRouterClient

STAGES = {"l3": [("L3", "qo"), ("L3", "qa")], "l13qo": [("L13", "qo")], "l13qa": [("L13", "qa")]}
STAGE_LIMIT_X = 2.0     # halt if a stage costs more than this multiple of its pilot-based projection


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="l3,l13qo,l13qa")
    ap.add_argument("--workers", type=int, default=16, help="parallel calls for Jev and R7 (fast)")
    ap.add_argument("--workers-luna", type=int, default=48, help="parallel calls for the slow reasoning chat model")
    args = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
    keys = base.load_keys()
    if not (keys["OPENROUTER_API_KEY"] and keys["OPENAI_API_KEY"]):
        sys.exit("both keys must be set in .env")
    tab, scd = ROOT / "results" / "tables", ROOT / "results" / "scores"
    cdir = ROOT / cfg["paths"]["cache_dir"]

    q = pd.read_parquet(ROOT / "data/processed/queries.parquet")
    o = pd.read_parquet(ROOT / "data/processed/outcomes.parquet")
    ladders = json.loads((ROOT / "data/processed/ladders.json").read_text())
    qcols = q[["qid", "query"]]
    proj = pd.read_csv(tab / "pilot_projection.csv")

    spend = SpendTracker(cfg["budget"]["cap_usd"], prices_from_config(cfg), tab / "spend.csv")
    print("start:", spend.summary(), flush=True)
    orc = OpenRouterClient(keys["OPENROUTER_API_KEY"], cfg["openrouter"]["base_url"])
    oai = OpenAIClient(keys["OPENAI_API_KEY"], cfg["routers"]["openai"]["base_url"])
    jc, lc, dc = (JsonlCache(cdir / f"{n}.jsonl") for n in ("jev", "luna_stated", "openai_decisions"))
    R = cfg["routers"]
    od = R["openai_decisions"]
    dprices = dict(price_in=od["price_per_1m_input_usd"], price_cached=od["price_per_1m_cached_input_usd"], price_out=od["price_per_1m_output_usd"])

    def scorer(router: str, mode: str):
        w = args.workers
        if router == "jev":
            return JevScorer(orc, R["jev"]["model"], jc, spend, prompt_version=R["jev"]["prompt_variant"][mode], workers=w)
        if router == "luna_stated":
            oc = R["openai"]
            return OpenAIScorer(oai, oc["model"], lc, spend, kind="stated", prompt_version=oc["prompt_variant"][mode], temperature=oc["temperature"],
                                max_tokens_param=oc["max_tokens_param"], max_tokens=oc["max_tokens"], extra_body=oc["extra_body"],
                                router=oc["router_name"], workers=args.workers_luna)
        return OpenAIDecisionsScorer(oai, od["model"], dc, spend, prompt_version=od["prompt_variant"][mode], qtype=od["question_type"], workers=w, **dprices)

    routers_for = {"L3": ["jev", "openai_decisions", "luna_stated"], "L13": ["jev", "openai_decisions"]}
    done = []
    for stage in [s.strip() for s in args.stages.split(",") if s.strip()]:
        before_stage = spend.total
        for ladder, mode in STAGES[stage]:
            models = ladders[ladder]
            pairs = (o[o["model"].isin(models)].merge(qcols, on="qid")[["qid", "model", "query", "prediction", "raw_output_tail"]])   # no label columns
            frames = []
            for router in routers_for[ladder]:
                t0, s0 = time.time(), spend.total
                sc = scorer(router, mode)
                df = sc.score_qo(qcols, models, ladder) if mode == "qo" else sc.score_qa(pairs, models, ladder)
                base.validate_scores(df)
                frames.append(df)
                trunc = f"  truncated {sc.n_truncated}" if hasattr(sc, "n_truncated") else ""
                print(f"  {ladder} {mode} {router:17s} variant {df['variant'].iloc[0]:3s} {len(df):6d} rows  NaN {df['p'].isna().mean():.4f}{trunc}  "
                      f"{time.time() - t0:7.1f}s  new spend ${spend.total - s0:.4f}  | total ${spend.total:.3f}", flush=True)
            out = pd.concat(frames, ignore_index=True)
            expected = len(q) * len(models)
            for router, g in out.groupby("router"):
                assert len(g) == expected, f"{router} {ladder} {mode}: {len(g)} rows, expected {expected}"
                assert not g.duplicated(["qid", "model"]).any(), f"{router} {ladder} {mode}: duplicate pairs"
            out.to_parquet(scd / f"scores_{ladder}_{mode}.parquet", index=False)
            done.append(out)
        stage_usd = spend.total - before_stage
        want = {"l3": proj["usd_L3"].sum(), "l13qo": proj.loc[proj["mode"] == "qo", "usd_L13_approx"].sum(),
                "l13qa": proj.loc[proj["mode"] == "qa", "usd_L13_approx"].sum()}[stage]
        print(f"stage {stage}: ${stage_usd:.3f} vs projected ${want:.3f}", flush=True)
        if stage_usd > STAGE_LIMIT_X * max(want, 0.05):
            sys.exit(f"HALT: stage {stage} cost ${stage_usd:.2f}, more than {STAGE_LIMIT_X}x its projection (${want:.2f}). Investigate before continuing.")

    # merge every stage file present (a partial run still merges what exists)
    files = sorted(scd.glob("scores_L*_q*.parquet"))
    merged = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    base.validate_scores(merged)
    merged.to_parquet(scd / "scores.parquet", index=False)
    nan = (merged.groupby(["router", "mode", "ladder", "variant"])["p"].agg(n="size", n_nan=lambda s: int(s.isna().sum()))
           .assign(nan_rate=lambda d: d["n_nan"] / d["n"]).reset_index())
    nan.to_csv(tab / "nan_rates.csv", index=False)
    print("\nmerged", len(merged), "rows from", [f.name for f in files])
    print(nan.round(5).to_string(index=False))
    print("\nFINAL:", spend.summary())
    print("HTTP calls incl. retries: OpenRouter", orc.n_http, "| OpenAI", oai.n_http)


if __name__ == "__main__":
    main()
