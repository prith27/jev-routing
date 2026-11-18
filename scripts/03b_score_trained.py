"""R4 trained baseline on L3: OpenAI text-embedding-3-small + one logistic regression per ladder model (HLD 8.3).

Fit on the train split, C tuned on val by Brier, predictions for every query. Query-only mode embeds the query once
(cost on rung 1); query+answer mode embeds the rendered (query + answer tail) text per pair. Router cost is the
estimated embedding cost per text. Writes results/scores/scores_trained_L3_<mode>.parquet. Resumable via
cache/openai_embedding.jsonl. This is a reference for "what learning from labels adds", not a competitor to Jev.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import yaml

from src import prompts
from src.cache import JsonlCache, SpendTracker, prices_from_config
from src.scorers import base, trained
from src.scorers.openrouter import OpenAIClient


def clip_for_embedding(text: str, limit: int = 8000, head: int = 2500) -> str:
    """text-embedding-3-small accepts 8,192 tokens per input; code- and symbol-heavy text can exceed that within our
    14K-character prompts. Over the limit, keep the start (the query) and the end (where the final answer sits)."""
    return text if len(text) <= limit else text[:head] + "\n[...]\n" + text[-(limit - head):]


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
    key = base.load_keys()["OPENAI_API_KEY"]
    if not key:
        sys.exit("OPENAI_API_KEY missing")
    tab, scd = ROOT / "results" / "tables", ROOT / "results" / "scores"
    q = pd.read_parquet(ROOT / "data/processed/queries.parquet").sort_values("qid").reset_index(drop=True)
    o = pd.read_parquet(ROOT / "data/processed/outcomes.parquet")
    models = json.loads((ROOT / "data/processed/ladders.json").read_text())["L3"]
    qids, split = q["qid"].tolist(), q["split"].to_numpy()
    Y = o[o["model"].isin(models)].pivot(index="qid", columns="model", values="correct").loc[qids, models].to_numpy(float)

    spend = SpendTracker(cfg["budget"]["cap_usd"], prices_from_config(cfg), tab / "spend.csv")
    client = OpenAIClient(key, cfg["routers"]["openai"]["base_url"])
    cache = JsonlCache(ROOT / cfg["paths"]["cache_dir"] / "openai_embedding.jsonl")
    emb_model = cfg["routers"]["openai"]["embedding_model"]
    print("start:", spend.summary(), flush=True)

    # ---- query-only: embed each query once
    texts = [clip_for_embedding(prompts.render_state(prompts.PromptInput(qid=r.qid, query=r.query), "qo")[0]) for r in q.itertuples()]
    Xq, cq = trained.embed_texts(texts, client, cache, emb_model, spend)
    costs = np.zeros((len(qids), len(models))); costs[:, 0] = cq                       # one embedding per query, always paid
    qo = trained.score(qids, models, {m: Xq for m in models}, Y, split, "qo", "L3", costs=costs)
    base.validate_scores(qo)
    qo.to_parquet(scd / "scores_trained_L3_qo.parquet", index=False)
    print("QO done:", len(qo), "rows; spend", spend.summary(), flush=True)

    # ---- query+answer: embed the rendered (query + answer) text per pair
    qtext = q.set_index("qid")["query"]
    X_by_model, cost_cols = {}, []
    for m in models:
        om = o[o["model"] == m].set_index("qid").loc[qids]
        tx = [clip_for_embedding(prompts.render_state(prompts.PromptInput(qid=i, query=qtext[i], model=m, prediction=om.loc[i, "prediction"],
                                                                           raw_output_tail=om.loc[i, "raw_output_tail"]), "qa")[0]) for i in qids]
        X, c = trained.embed_texts(tx, client, cache, emb_model, spend)
        X_by_model[m] = X
        cost_cols.append(c)
        print(f"  QA embeddings for {m}: {len(tx)} texts", flush=True)
    qa = trained.score(qids, models, X_by_model, Y, split, "qa", "L3", costs=np.column_stack(cost_cols))
    base.validate_scores(qa)
    qa.to_parquet(scd / "scores_trained_L3_qa.parquet", index=False)
    print("QA done:", len(qa), "rows; spend", spend.summary(), "| HTTP calls", client.n_http)


if __name__ == "__main__":
    main()
