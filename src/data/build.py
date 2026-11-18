"""Build outcomes, difficulty tags, sample, splits and ladders (HLD 5.4-5.7, 6).

Pure functions take DataFrames and return DataFrames; `build_all` does the I/O.
Nothing here ever writes `ground_truth` to disk, so routers cannot see it (HLD 7.4).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]


# ----------------------------------------------------------------------------- loading
def load_config() -> dict:
    return yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())


def _read_split_file(path: Path, dataset: str, model: str, tail_chars: int) -> pd.DataFrame:
    recs = json.loads(path.read_text())["records"]
    return pd.DataFrame({
        "qid": [f"{dataset}:{r['index']}" for r in recs],
        "dataset": dataset,
        "model": model,
        "score": [float(r["score"]) for r in recs],
        "cost": [float(r["cost"]) for r in recs],
        "prompt_tokens": [int(float(r["prompt_tokens"])) for r in recs],
        "completion_tokens": [int(float(r["completion_tokens"])) for r in recs],
        "prediction": [str(r["prediction"]) for r in recs],
        "raw_output_tail": [(r.get("raw_output") or "")[-tail_chars:] for r in recs],
        "query": [r["origin_query"] for r in recs],
    })


def load_raw(cfg: dict, raw_dir: Path | None = None) -> pd.DataFrame:
    """Long table of every (query, model) record for the kept datasets and 13 models."""
    raw_dir = raw_dir or ROOT / cfg["data"]["raw_dir"]
    tail = cfg["truncation"]["answer_tail_chars"]
    frames = []
    for ds in cfg["data"]["datasets_keep"]:
        d = cfg["data"]["dataset_dirs"][ds]
        for display, folder in cfg["data"]["models"].items():
            files = sorted((raw_dir / d["dir"] / d["split"] / folder).glob("*.json"))
            if len(files) != 1:
                raise FileNotFoundError(f"{ds}/{display}: expected 1 json file, found {len(files)}")
            frames.append(_read_split_file(files[0], ds, display, tail))
    return pd.concat(frames, ignore_index=True)


# ----------------------------------------------------------------------------- cleaning / tags
def binarize(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    df = df.copy()
    df["correct"] = (df["score"] >= threshold).astype(int)
    return df


def drop_incomplete(df: pd.DataFrame, n_models: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop queries missing any model. Returns (clean df, per-dataset drop log)."""
    cnt = df.groupby("qid")["model"].nunique()
    keep = cnt[cnt == n_models].index
    seen = df.groupby("dataset")["qid"].nunique().rename("n_queries_seen")
    kept = df[df["qid"].isin(keep)]
    kept_n = kept.groupby("dataset")["qid"].nunique().rename("n_queries_kept")
    log = pd.concat([seen, kept_n], axis=1).fillna(0).astype(int)
    log["n_dropped_missing_model"] = log["n_queries_seen"] - log["n_queries_kept"]
    return kept, log.reset_index()


def audit_predictions(df: pd.DataFrame, max_distinct: int = 12, min_purity: float = 0.99, min_lift: float = 0.05) -> set[str]:
    """Datasets whose `prediction` almost perfectly determines `correct`, i.e. looks like a grader verdict.

    Flags a dataset if it has few distinct prediction values and predicting `correct` from them is at least
    `min_purity` accurate AND beats the majority-class baseline by `min_lift` (so a dataset that is simply 99%
    correct is not flagged). Genuine multiple-choice letters (GPQA, MMLU-Pro) are far from pure and pass.
    """
    flagged = set()
    for ds, g in df.groupby("dataset"):
        p = g["prediction"].astype(str).str.strip()
        if p.nunique() > max_distinct:
            continue
        stats = g.groupby(p)["correct"].agg(["size", "mean"])
        purity = float((stats["size"] * np.maximum(stats["mean"], 1 - stats["mean"])).sum() / stats["size"].sum())
        base = float(max(g["correct"].mean(), 1 - g["correct"].mean()))
        if purity >= min_purity and purity - base >= min_lift:
            flagged.add(ds)
    return flagged


def blank_verdict_predictions(df: pd.DataFrame, datasets: list[str]) -> pd.DataFrame:
    """Replace `prediction` with "" for datasets where it is the grader's verdict. Routers then see only the
    model's response text for those datasets."""
    df = df.copy()
    df.loc[df["dataset"].isin(datasets), "prediction"] = ""
    return df


def tag_difficulty(df: pd.DataFrame, hard: list[int], regular_min: int) -> pd.DataFrame:
    """Per-query table: qid, dataset, n_correct, group in {unsolvable, hard, regular}."""
    q = df.groupby(["qid", "dataset"], as_index=False)["correct"].sum().rename(columns={"correct": "n_correct"})

    def tag(n: int) -> str:
        if n == 0:
            return "unsolvable"
        if n in hard:
            return "hard"
        if n >= regular_min:
            return "regular"
        raise ValueError(f"n_correct={n} fits no group; check difficulty config")

    q["group"] = q["n_correct"].map(tag)
    return q


# ----------------------------------------------------------------------------- sampling
def allocate(target: int, avail: dict[str, int]) -> dict[str, int]:
    """Spread `target` as evenly as availability allows (water-filling).

    Each key gets at most avail[key]; capped keys release their share to the rest.
    Remainder from integer division goes to the keys with most spare capacity, ties by name.
    """
    alloc = {k: 0 for k in avail}
    remaining = min(target, sum(avail.values()))
    open_keys = {k for k, v in avail.items() if v > 0}
    while remaining > 0 and open_keys:
        share, extra = divmod(remaining, len(open_keys))
        capped = {k for k in open_keys if avail[k] - alloc[k] <= share}
        if capped:
            for k in capped:
                remaining -= avail[k] - alloc[k]
                alloc[k] = avail[k]
            open_keys -= capped
            continue
        order = sorted(open_keys, key=lambda k: (-(avail[k] - alloc[k]), k))
        for i, k in enumerate(order):
            alloc[k] += share + (1 if i < extra else 0)
        remaining = 0
    return alloc


def stratified_sample(tags: pd.DataFrame, n_hard: int, n_regular: int, seed: int) -> pd.DataFrame:
    """Sample n_hard + n_regular queries, stratified by dataset inside each group."""
    rng = np.random.default_rng(seed)
    picks = []
    for group, target in (("hard", n_hard), ("regular", n_regular)):
        sub = tags[tags["group"] == group]
        avail = sub.groupby("dataset").size().to_dict()
        alloc = allocate(target, avail)
        for ds in sorted(alloc):
            ids = sub.loc[sub["dataset"] == ds, "qid"].sort_values().to_numpy()
            chosen = rng.choice(ids, size=alloc[ds], replace=False) if alloc[ds] else []
            picks.extend(chosen)
    return tags[tags["qid"].isin(set(picks))].reset_index(drop=True)


def assign_splits(sample: pd.DataFrame, ratios: dict[str, float], seed: int) -> pd.DataFrame:
    """Stratified train/val/test split by (dataset, group) using largest-remainder counts."""
    rng = np.random.default_rng(seed)
    names = list(ratios)
    out = sample.copy()
    out["split"] = ""
    for _, idx in out.groupby(["dataset", "group"]).groups.items():
        idx = np.array(sorted(idx))
        rng.shuffle(idx)
        raw = np.array([ratios[n] * len(idx) for n in names])
        counts = np.floor(raw).astype(int)
        rem = len(idx) - counts.sum()
        for j in np.argsort(-(raw - counts), kind="stable")[:rem]:
            counts[j] += 1
        start = 0
        for n, c in zip(names, counts):
            out.loc[idx[start:start + c], "split"] = n
            start += c
    return out


def add_weights(queries: pd.DataFrame, tags: pd.DataFrame) -> pd.DataFrame:
    """Reweighting to the natural hard/regular ratio (HLD 5.6).

    Natural ratio = hard : regular among solvable queries in the full pool. Weight of a
    sampled query = N_pool[group] / n_sample[group], so the weighted group totals match
    the pool. Weights are applied within each split too (using the split's own group counts
    scaled to the pool share), so reweighted test metrics stay meaningful.
    """
    pool = tags[tags["group"].isin(["hard", "regular"])]
    pool_frac = pool["group"].value_counts(normalize=True)
    out = queries.copy()
    out["weight"] = 0.0
    for split, sub in out.groupby("split"):
        grp_frac = sub["group"].value_counts(normalize=True)
        out.loc[sub.index, "weight"] = sub["group"].map(lambda g: pool_frac[g] / grp_frac[g])
    return out


# ----------------------------------------------------------------------------- ladders
def model_stats(outcomes: pd.DataFrame, qids: set[str]) -> pd.DataFrame:
    sub = outcomes[outcomes["qid"].isin(qids)]
    return sub.groupby("model").agg(mean_cost=("cost", "mean"), accuracy=("correct", "mean")).reset_index()


def build_l3(stats: pd.DataFrame, min_frac: float) -> tuple[list[str], dict]:
    """Deterministic L3 rule (HLD 6.1). Returns ([cheap, mid, strong], intermediates)."""
    best = stats.sort_values(["accuracy", "mean_cost", "model"], ascending=[False, True, True]).iloc[0]
    strong, strong_cost = best["model"], best["mean_cost"]
    acc_floor = min_frac * best["accuracy"]
    eligible = stats[stats["accuracy"] >= acc_floor]
    cheap_row = eligible.sort_values(["mean_cost", "model"]).iloc[0]
    cheap, cheap_cost = cheap_row["model"], cheap_row["mean_cost"]
    gm = float(np.sqrt(cheap_cost * strong_cost))
    between = stats[(stats["mean_cost"] > cheap_cost) & (stats["mean_cost"] < strong_cost)]
    if cheap == strong or between.empty:
        raise ValueError(f"L3 rule degenerate: cheap={cheap}, strong={strong}, {len(between)} models between")
    mid_row = between.assign(d=(between["mean_cost"] - gm).abs()).sort_values(["d", "model"]).iloc[0]
    info = {"acc_floor": acc_floor, "geo_mean_cost": gm, "best_single_acc": best["accuracy"]}
    return [cheap, mid_row["model"], strong], info


def build_l13(stats: pd.DataFrame) -> list[str]:
    return stats.sort_values(["mean_cost", "model"])["model"].tolist()


def ladders_table(stats: pd.DataFrame, l3: list[str], info: dict, l13: list[str]) -> pd.DataFrame:
    s = stats.set_index("model")
    rows = []
    for name, models in (("L3", l3), ("L13", l13)):
        for i, m in enumerate(models, 1):
            rows.append({"ladder": name, "rung": i, "model": m, "mean_train_cost": s.loc[m, "mean_cost"],
                         "train_accuracy": s.loc[m, "accuracy"],
                         "l3_acc_floor": info["acc_floor"] if name == "L3" else np.nan,
                         "l3_geo_mean_cost": info["geo_mean_cost"] if name == "L3" else np.nan})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- orchestration
def build_all(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    out_dir = ROOT / cfg["data"]["processed_dir"]
    tab_dir = ROOT / cfg["paths"]["results_dir"] / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)
    seed = cfg["seed"]
    n_models = len(cfg["data"]["models"])

    raw = binarize(load_raw(cfg), cfg["data"]["correct_threshold"])
    clean, drop_log = drop_incomplete(raw, n_models)
    # LEAK GUARD: refuse to build if any dataset's `prediction` leaks correctness beyond those we already blank.
    known = set(cfg["data"].get("prediction_is_grader_verdict", []))
    unexpected = audit_predictions(clean) - known
    if unexpected:
        raise RuntimeError(f"`prediction` determines `correct` in {sorted(unexpected)}: it looks like a grader verdict. "
                           "Add the dataset to data.prediction_is_grader_verdict after checking, or fix the source.")
    clean = blank_verdict_predictions(clean, sorted(known))
    leftover = audit_predictions(clean)
    if leftover:
        raise RuntimeError(f"label leak remains after blanking: {sorted(leftover)}")
    # query text: one per qid, taken from the first model's record (HLE has a whitespace-only variant)
    first = clean["model"].iloc[0]
    qtext = clean.loc[clean["model"] == first, ["qid", "query"]].drop_duplicates("qid")
    n_text_variants = int((clean.groupby("qid")["query"].nunique() > 1).sum())

    tags = tag_difficulty(clean, cfg["difficulty"]["hard_n_correct"], cfg["difficulty"]["regular_min_n_correct"])
    sample = stratified_sample(tags, cfg["sampling"]["n_hard"], cfg["sampling"]["n_regular"], seed)
    queries = assign_splits(sample, cfg["sampling"]["split"], seed)
    queries = add_weights(queries, tags).merge(qtext, on="qid", how="left")

    sampled = set(queries["qid"])
    outcomes = clean[clean["qid"].isin(sampled)].drop(columns=["query", "score"]).reset_index(drop=True)
    outcomes.to_parquet(out_dir / "outcomes.parquet", index=False)
    queries.to_parquet(out_dir / "queries.parquet", index=False)
    clean[["qid", "dataset", "model", "correct"]].to_parquet(out_dir / "pool_correct.parquet", index=False)
    tags.to_parquet(out_dir / "pool_tags.parquet", index=False)

    # sample_counts.csv: per (dataset, group): pool count, sampled count, drops, unsolvable
    pool_c = tags.groupby(["dataset", "group"]).size().rename("n_pool")
    samp_c = queries.groupby(["dataset", "group"]).size().rename("n_sampled")
    counts = pd.concat([pool_c, samp_c], axis=1).fillna(0).astype(int).reset_index()
    counts = counts.merge(drop_log[["dataset", "n_queries_seen", "n_dropped_missing_model"]], on="dataset")
    solvable = tags[tags["group"] != "unsolvable"]
    nat = solvable.groupby("group").size()
    counts["natural_group_frac"] = counts["group"].map(lambda g: nat[g] / nat.sum() if g in nat else np.nan)
    counts.to_csv(tab_dir / "sample_counts.csv", index=False)
    queries.groupby(["dataset", "group", "split"]).size().rename("n").reset_index().to_csv(
        tab_dir / "split_counts.csv", index=False)

    # ladders from TRAIN only
    train_ids = set(queries.loc[queries["split"] == "train", "qid"])
    stats = model_stats(outcomes, train_ids)
    l3, info = build_l3(stats, cfg["ladders"]["cheap_min_acc_frac_of_best"])
    l13 = build_l13(stats)
    ladders_table(stats, l3, info, l13).to_csv(tab_dir / "ladders.csv", index=False)
    (out_dir / "ladders.json").write_text(json.dumps({"L3": l3, "L13": l13}, indent=2))

    return {"drop_log": drop_log, "counts": counts, "l3": l3, "l13": l13, "info": info,
            "n_text_variants": n_text_variants, "queries": queries, "outcomes": outcomes, "tags": tags}
