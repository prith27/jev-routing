"""Pilot: 100 validation queries, 3 phrasings per router, both modes, L3 (HLD F7, checklist Phase 2).

Routers: R1 Jev, R2 gpt-6-luna chat stated probability (luna_stated), R7 OpenAI Decisions (choice v1-v3, plus predicate v1).
Writes (all resumable from cache/, so a rerun costs nothing):
  results/scores/pilot_scores.parquet     every (router, mode, variant, qid, model) score with cost_usd
  results/tables/prompt_sensitivity.csv   per (router, mode, variant): parse rate, Brier, AUROC, ECE, ties, cost, time
  results/tables/prompt_choice.csv        phrasing picked per (router, mode) by lowest validation Brier (ties -> v1)
  results/tables/repeat_noise.csv         run-to-run variation on identical requests (Jev, R7)
  results/tables/pilot_projection.csv     full-run spend projected from the pilot's actual per-call costs
  results/tables/spend.csv                every paid call (provider-reported or estimated)
  results/pilot/prompt_spotcheck.txt      10 rendered prompts to read by eye
Labels (correctness) are used only to score the pilot; scorers receive only whitelisted columns.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import yaml

from src import metrics as mt
from src import prompts
from src.cache import JsonlCache, SpendTracker, prices_from_config
from src.scorers import base
from src.scorers.jev import JevScorer
from src.scorers.openai_decisions import OpenAIDecisionsScorer
from src.scorers.openai_llm import OpenAIScorer
from src.scorers.openrouter import OpenAIClient, OpenRouterClient

N_PER_GROUP, N_NOISE, PILOT_CAP_USD = 50, 50, 5.0
VERSIONS = ("v1", "v2", "v3")


def pick_pilot_queries(q: pd.DataFrame, seed: int) -> pd.DataFrame:
    val = q[q["split"] == "val"]
    rng = np.random.default_rng(seed)
    parts = []
    for g in ("hard", "regular"):
        ids = val.loc[val["group"] == g, "qid"].sort_values().to_numpy()
        parts.append(rng.choice(ids, size=N_PER_GROUP, replace=False))
    keep = set(np.concatenate(parts))
    return val[val["qid"].isin(keep)].sort_values("qid").reset_index(drop=True)


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
    keys = base.load_keys()
    if not (keys["OPENROUTER_API_KEY"] and keys["OPENAI_API_KEY"]):
        sys.exit("both keys must be set in .env (make check-keys)")
    tab, sc_dir, pilot_dir = ROOT / "results" / "tables", ROOT / "results" / "scores", ROOT / "results" / "pilot"
    for d in (tab, sc_dir, pilot_dir):
        d.mkdir(parents=True, exist_ok=True)

    q = pd.read_parquet(ROOT / "data/processed/queries.parquet")
    o = pd.read_parquet(ROOT / "data/processed/outcomes.parquet")
    ladder = json.loads((ROOT / "data/processed/ladders.json").read_text())["L3"]
    pq = pick_pilot_queries(q, cfg["seed"])
    qcols = pq[["qid", "query"]]
    pairs = (o[o["qid"].isin(pq["qid"]) & o["model"].isin(ladder)]
             .merge(qcols, on="qid")[["qid", "model", "query", "prediction", "raw_output_tail"]])   # no label columns
    truth = o[o["qid"].isin(pq["qid"]) & o["model"].isin(ladder)][["qid", "model", "correct"]]
    group = pq.set_index("qid")["group"]
    print(f"pilot: {len(pq)} val queries ({(pq.group == 'hard').sum()} hard, {(pq.group == 'regular').sum()} regular), "
          f"{len(pairs)} (query, model) pairs, ladder {ladder}")

    spend = SpendTracker(PILOT_CAP_USD, prices_from_config(cfg), tab / "spend.csv")
    print("spend so far:", spend.summary())
    cdir = ROOT / cfg["paths"]["cache_dir"]
    orc = OpenRouterClient(keys["OPENROUTER_API_KEY"], cfg["openrouter"]["base_url"])
    oai = OpenAIClient(keys["OPENAI_API_KEY"], cfg["routers"]["openai"]["base_url"])
    jc, lc, dc = JsonlCache(cdir / "jev.jsonl"), JsonlCache(cdir / "luna_stated.jsonl"), JsonlCache(cdir / "openai_decisions.jsonl")
    ocfg, dcfg = cfg["routers"]["openai"], cfg["routers"]["openai_decisions"]
    dprices = dict(price_in=dcfg["price_per_1m_input_usd"], price_cached=dcfg["price_per_1m_cached_input_usd"],
                   price_out=dcfg["price_per_1m_output_usd"])

    def luna(v):
        return OpenAIScorer(oai, ocfg["model"], lc, spend, kind="stated", prompt_version=v, temperature=ocfg["temperature"],
                            max_tokens_param=ocfg["max_tokens_param"], max_tokens=ocfg["max_tokens"], extra_body=ocfg["extra_body"],
                            router=ocfg["router_name"], workers=48)

    def scorers():
        for v in VERSIONS:
            yield "jev", v, JevScorer(orc, cfg["routers"]["jev"]["model"], jc, spend, prompt_version=v)
            yield ocfg["router_name"], v, luna(v)
            yield "openai_decisions", v, OpenAIDecisionsScorer(oai, dcfg["model"], dc, spend, prompt_version=v, qtype="choice", **dprices)
        yield "openai_decisions", "v1", OpenAIDecisionsScorer(oai, dcfg["model"], dc, spend, prompt_version="v1", qtype="predicate", **dprices)

    frames, timing, served = [], {}, set()
    for router, v, sc in scorers():
        for mode in ("qo", "qa"):
            t0 = time.time()
            before = spend.total
            df = sc.score_qo(qcols, ladder, "L3") if mode == "qo" else sc.score_qa(pairs, ladder, "L3")
            base.validate_scores(df)
            frames.append(df)
            served |= {f"{router}:{m}" for m in getattr(sc, "served_models", set())}
            timing[(router, mode, df["variant"].iloc[0])] = (time.time() - t0, spend.total - before)
            print(f"  {router:17s}{mode} {df['variant'].iloc[0]:13s} {len(df):4d} rows  {time.time() - t0:6.1f}s  new spend ${spend.total - before:.5f}", flush=True)
    scores = pd.concat(frames, ignore_index=True)
    scores.to_parquet(sc_dir / "pilot_scores.parquet", index=False)

    # ---------------------------------------------------------------- per-variant metrics
    rows = []
    for (router, mode, variant), g in scores.groupby(["router", "mode", "variant"]):
        d = g.merge(truth, on=["qid", "model"])
        ok = d.dropna(subset=["p"])
        P = ok.pivot(index="qid", columns="model", values="p").reindex(columns=ladder)
        C = ok.pivot(index="qid", columns="model", values="correct").reindex(columns=ladder)
        full = P.dropna().index
        wr = [mt.auroc(P[m].loc[full], C[m].loc[full]) for m in ladder] if len(full) > 5 else [np.nan]
        n_calls = d["qid"].nunique() if (mode == "qo" and router in ("jev", "openai_decisions")) else len(d)
        t, spent = timing[(router, mode, variant)]
        rows.append({"router": router, "mode": mode, "variant": variant, "n_pairs": len(d), "parse_rate": 1 - d["p"].isna().mean(),
                     "brier": mt.brier(ok["p"], ok["correct"]), "auroc_pooled": mt.auroc(ok["p"], ok["correct"]),
                     "auroc_within_rung_mean": float(np.nanmean(wr)), "ece": mt.ece(ok["p"], ok["correct"], 10),
                     "mean_p": ok["p"].mean(), "std_p": ok["p"].std(), "n_unique_p": ok["p"].nunique(),
                     "frac_saturated": float(((ok["p"] >= 0.9999) | (ok["p"] <= 1e-4)).mean()),
                     "frac_in_largest_tie": float(ok["p"].round(6).value_counts(normalize=True).iloc[0]),
                     "n_calls": n_calls, "cost_total_usd": d["cost_usd"].sum(), "cost_per_call_usd": d["cost_usd"].sum() / n_calls,
                     "seconds": t, "base_rate": ok["correct"].mean()})
    sens = pd.DataFrame(rows)
    sens.to_csv(tab / "prompt_sensitivity.csv", index=False)

    # choice: lowest validation Brier among v1-v3 (R7 choice only; predicate is reported, not selected)
    cand = sens[~sens["variant"].str.contains("predicate")].sort_values(["router", "mode", "brier", "variant"])
    choice = cand.groupby(["router", "mode"]).head(1)[["router", "mode", "variant", "brier", "parse_rate"]].reset_index(drop=True)
    choice.to_csv(tab / "prompt_choice.csv", index=False)

    # ---------------------------------------------------------------- repeat noise (Jev, R7) on N_NOISE queries
    noise = []
    sub, sub_pairs = qcols.head(N_NOISE), pairs[pairs["qid"].isin(qcols.head(N_NOISE)["qid"])]
    for router, mk in (("jev", lambda: JevScorer(orc, cfg["routers"]["jev"]["model"], jc, spend, prompt_version="v1")),
                       ("openai_decisions", lambda: OpenAIDecisionsScorer(oai, dcfg["model"], dc, spend, prompt_version="v1", qtype="choice", **dprices)),
                       (ocfg["router_name"], lambda: luna("v1"))):
        for mode in ("qo", "qa"):
            draws = []
            for rep in (0, 1, 2):
                s = mk(); s.repeat = rep
                draws.append((s.score_qo(sub, ladder, "L3") if mode == "qo" else s.score_qa(sub_pairs, ladder, "L3"))
                             .set_index(["qid", "model"])["p"].rename(f"rep{rep}"))
            m = pd.concat(draws, axis=1).dropna()
            rng_ = m.max(axis=1) - m.min(axis=1)
            noise.append({"router": router, "mode": mode, "n_pairs": len(m), "frac_identical_across_3_draws": float((rng_ == 0).mean()),
                          "mean_range": rng_.mean(), "max_range": rng_.max(), "mean_std": m.std(axis=1).mean(),
                          "corr_rep0_rep1": m["rep0"].corr(m["rep1"]),
                          "frac_values_on_0.01_grid": float((np.abs(m.values * 100 - np.round(m.values * 100)) < 1e-6).mean())})
    pd.DataFrame(noise).to_csv(tab / "repeat_noise.csv", index=False)

    # ---------------------------------------------------------------- full-run projection from actual pilot costs
    sel = choice.merge(sens, on=["router", "mode", "variant"])
    n_total = len(q)           # 2,000 sampled queries
    proj = []
    for _, r in sel.iterrows():
        per_call = r["cost_per_call_usd"]
        calls_l3 = n_total if (r["mode"] == "qo" and r["router"] in ("jev", "openai_decisions")) else n_total * 3
        calls_l13 = (n_total if r["mode"] == "qo" else n_total * 13) if r["router"] in ("jev", "openai_decisions") else 0   # luna chat is not run on L13
        scale_l13_qo = 3.0 if (r["mode"] == "qo" and r["router"] in ("jev", "openai_decisions")) else 1.0   # 13 questions per call, rough
        proj.append({"router": r["router"], "mode": r["mode"], "variant": r["variant"], "pilot_cost_per_call_usd": per_call,
                     "calls_L3": calls_l3, "usd_L3": per_call * calls_l3, "calls_L13": calls_l13,
                     "usd_L13_approx": per_call * calls_l13 * scale_l13_qo})
    proj = pd.DataFrame(proj)
    proj.to_csv(tab / "pilot_projection.csv", index=False)

    # ---------------------------------------------------------------- spot-check prompts
    rs = np.random.default_rng(cfg["seed"])
    out = []
    pick = pairs.iloc[rs.choice(len(pairs), size=10, replace=False)]
    for i, r in enumerate(pick.to_dict("records"), 1):
        qo = prompts.PromptInput.from_row({**r, "model": r["model"]}, "qo")
        qa = prompts.PromptInput.from_row(r, "qa")
        st_qo, f_qo = prompts.render_state(qo, "qo"); st_qa, f_qa = prompts.render_state(qa, "qa")
        out.append(f"##### {i}. {r['qid']} / {r['model']}  (group {group[r['qid']]})  flags qo={f_qo} qa={f_qa}\n"
                   f"--- Jev QO questions: {json.dumps(prompts.jev_request(qo, 'qo', 'v1', 'M', ladder)['questions']['m1'])}\n"
                   f"--- R2 QO user message:\n{prompts.openai_messages(qo, 'stated', 'qo', 'v1')[1]['content'][:600]}\n"
                   f"--- QA state (first 500 / last 400 chars):\n{st_qa[:500]}\n   [...]\n{st_qa[-400:]}\n")
    (pilot_dir / "prompt_spotcheck.txt").write_text("\n".join(out))
    tail_has = float(np.mean([str(r.prediction).strip() != "" and str(r.prediction).strip()[-60:] in str(r.raw_output_tail) for r in pairs.itertuples()]))

    # ---------------------------------------------------------------- report
    pd.set_option("display.width", 250, "display.max_columns", 30)
    show = ["router", "mode", "variant", "parse_rate", "brier", "auroc_pooled", "auroc_within_rung_mean", "ece", "std_p", "n_unique_p",
            "frac_saturated", "frac_in_largest_tie", "cost_per_call_usd", "seconds"]
    print("\n== prompt sensitivity (val, 100 queries)\n", sens[show].round(4).to_string(index=False))
    print("\n== chosen phrasing (lowest val Brier)\n", choice.round(4).to_string(index=False))
    print("\n== repeat noise (identical requests, 3 draws)\n", pd.DataFrame(noise).round(4).to_string(index=False))
    print("\n== full-run projection from pilot costs\n", proj.round(4).to_string(index=False))
    print(f"\nL3 core (chosen variants, both modes): ${proj['usd_L3'].sum():.2f}   L13 approx: ${proj['usd_L13_approx'].sum():.2f}   "
          f"=> ${proj['usd_L3'].sum() + proj['usd_L13_approx'].sum():.2f} against the ${cfg['budget']['cap_usd']} cap")
    print("query truncation rate:", round(float((pq['query'].str.len() > prompts.QUERY_CHARS).mean()), 4),
          "| QA tail truncated rate:", round(float((pairs['raw_output_tail'].str.len() >= prompts.ANSWER_TAIL_CHARS).mean()), 4),
          "| prediction visible in tail:", round(tail_has, 3))
    print("served builds:", sorted(served))
    print("\nSPEND:", spend.summary())
    print("HTTP calls (incl. retries): OpenRouter", orc.n_http, "| OpenAI", oai.n_http)


if __name__ == "__main__":
    main()
