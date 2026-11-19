"""Two extra independent draws of the Luna chat router (R2) on the validation and test queries of L3.

The Luna chat router reasons before answering and is noisy from draw to draw (pilot correlation of two draws about
0.6), so a single draw is a noisy measurement. This script re-asks the identical requests twice more (cache-key
suffix -rep1, -rep2, as in the pilot noise test) for every val/test query in both modes. scripts/04_analyze.py
then uses the mean of the three draws on val and test (train is never used for R2), and charges the router cost of
all three calls. Writes results/scores/scores_luna_reps_L3_<mode>.parquet with a `rep` column. Resumable via cache/.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import yaml

from src.cache import JsonlCache, SpendTracker, prices_from_config
from src.scorers import base
from src.scorers.openai_llm import OpenAIScorer
from src.scorers.openrouter import OpenAIClient

REPS = (1, 2)


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
    key = base.load_keys()["OPENAI_API_KEY"]
    if not key:
        sys.exit("OPENAI_API_KEY missing")
    tab, scd = ROOT / "results" / "tables", ROOT / "results" / "scores"
    q = pd.read_parquet(ROOT / "data/processed/queries.parquet")
    q = q[q["split"].isin(["val", "test"])]
    o = pd.read_parquet(ROOT / "data/processed/outcomes.parquet")
    models = json.loads((ROOT / "data/processed/ladders.json").read_text())["L3"]
    qcols = q[["qid", "query"]]
    pairs = o[o["model"].isin(models) & o["qid"].isin(q["qid"])].merge(qcols, on="qid")[["qid", "model", "query", "prediction", "raw_output_tail"]]

    spend = SpendTracker(cfg["budget"]["cap_usd"], prices_from_config(cfg), tab / "spend.csv")
    print("start:", spend.summary(), flush=True)
    oc = cfg["routers"]["openai"]
    client = OpenAIClient(key, oc["base_url"])
    cache = JsonlCache(ROOT / cfg["paths"]["cache_dir"] / "luna_stated.jsonl")
    for mode in ("qo", "qa"):
        frames = []
        for rep in REPS:
            sc = OpenAIScorer(client, oc["model"], cache, spend, kind="stated", prompt_version=oc["prompt_variant"][mode], temperature=oc["temperature"],
                              max_tokens_param=oc["max_tokens_param"], max_tokens=oc["max_tokens"], extra_body=oc["extra_body"],
                              router=oc["router_name"], workers=48)
            sc.repeat = rep
            df = sc.score_qo(qcols, models, "L3") if mode == "qo" else sc.score_qa(pairs, models, "L3")
            base.validate_scores(df)
            frames.append(df.assign(rep=rep))
            print(f"  {mode} rep{rep}: {len(df)} rows, NaN {df['p'].isna().mean():.4f} | {spend.summary()}", flush=True)
        pd.concat(frames, ignore_index=True).to_parquet(scd / f"scores_luna_reps_L3_{mode}.parquet", index=False)
    print("FINAL:", spend.summary(), "| HTTP calls", client.n_http)


if __name__ == "__main__":
    main()
