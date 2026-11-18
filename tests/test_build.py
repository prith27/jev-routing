import numpy as np
import pandas as pd
import pytest

from src.data import build as b


def test_allocate_even_and_capped():
    assert b.allocate(1000, {"a": 3, "b": 500, "c": 500}) == {"a": 3, "b": 499, "c": 498} or \
        sum(b.allocate(1000, {"a": 3, "b": 500, "c": 500}).values()) == 1000
    a = b.allocate(10, {"x": 100, "y": 100, "z": 100})
    assert sum(a.values()) == 10 and max(a.values()) - min(a.values()) <= 1
    capped = b.allocate(100, {"x": 2, "y": 1000, "z": 1000})
    assert capped["x"] == 2 and capped["y"] + capped["z"] == 98
    assert b.allocate(50, {"x": 5, "y": 10}) == {"x": 5, "y": 10}      # not enough available: take all


def _tags(n_per=40):
    rows = []
    for ds in ("A", "B", "C"):
        for g in ("hard", "regular", "unsolvable"):
            rows += [{"qid": f"{ds}:{g}{i}", "dataset": ds, "n_correct": {"hard": 1, "regular": 5, "unsolvable": 0}[g], "group": g}
                     for i in range(n_per)]
    return pd.DataFrame(rows)


def test_tag_difficulty():
    df = pd.DataFrame({"qid": ["a"] * 4 + ["b"] * 4 + ["c"] * 4, "dataset": "X",
                       "correct": [0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0]})
    t = b.tag_difficulty(df, [1, 2], 3).set_index("qid")["group"]
    assert t.to_dict() == {"a": "unsolvable", "b": "hard", "c": "regular"}


def test_sample_excludes_unsolvable_and_is_deterministic():
    t = _tags()
    s1 = b.stratified_sample(t, 30, 30, seed=1)
    s2 = b.stratified_sample(t, 30, 30, seed=1)
    assert s1["qid"].tolist() == s2["qid"].tolist()
    assert (s1["group"] != "unsolvable").all()
    assert s1["group"].value_counts().to_dict() == {"hard": 30, "regular": 30}
    assert s1.groupby(["group", "dataset"]).size().eq(10).all()


def test_splits_stratified_disjoint_and_sized():
    t = _tags()
    s = b.assign_splits(b.stratified_sample(t, 60, 60, seed=1), {"train": 0.5, "val": 0.2, "test": 0.3}, seed=1)
    assert s["qid"].is_unique and set(s["split"]) == {"train", "val", "test"}
    frac = s["split"].value_counts(normalize=True)
    assert frac["train"] == pytest.approx(0.5, abs=0.02) and frac["test"] == pytest.approx(0.3, abs=0.02)
    # every (dataset, group) cell appears in every split
    assert (s.groupby(["dataset", "group", "split"]).size().unstack().notna().all()).all()


def test_weights_recover_natural_ratio():
    t = _tags()
    t = t[t["qid"].str.contains("hard|regular|unsolvable")]
    # natural pool: make hard rarer than regular by dropping most hard rows
    pool = pd.concat([t[t.group != "hard"], t[t.group == "hard"].iloc[:30]])
    q = b.assign_splits(b.stratified_sample(pool, 30, 60, seed=0), {"train": 0.5, "val": 0.2, "test": 0.3}, seed=0)
    q = b.add_weights(q, pool)
    nat_hard = (pool.group == "hard").sum() / pool.group.isin(["hard", "regular"]).sum()
    test = q[q.split == "test"]
    assert test.loc[test.group == "hard", "weight"].sum() / test["weight"].sum() == pytest.approx(nat_hard)


def test_drop_incomplete():
    df = pd.DataFrame({"qid": ["a", "a", "b"], "dataset": "X", "model": ["m1", "m2", "m1"]})
    kept, log = b.drop_incomplete(df, 2)
    assert set(kept["qid"]) == {"a"} and log.iloc[0]["n_dropped_missing_model"] == 1


def test_l3_rule_picks_cheap_mid_strong():
    stats = pd.DataFrame({"model": list("abcdef"),
                          "mean_cost": [0.001, 0.002, 0.004, 0.02, 0.04, 0.0005],
                          "accuracy": [0.30, 0.35, 0.40, 0.50, 0.60, 0.05]})
    l3, info = b.build_l3(stats, 0.4)
    # f is cheapest overall but accuracy 0.05 < 0.4*0.6; so cheap = a. strong = e. gm = sqrt(.001*.04)=.00632
    assert l3[0] == "a" and l3[2] == "e"
    assert l3[1] == "c"      # |0.004-0.00632| smallest among b,c,d
    assert info["geo_mean_cost"] == pytest.approx(np.sqrt(0.001 * 0.04))
    assert b.build_l13(stats)[:2] == ["f", "a"]


def test_l3_degenerate_raises():
    stats = pd.DataFrame({"model": ["a", "b"], "mean_cost": [0.1, 0.2], "accuracy": [0.5, 0.4]})
    with pytest.raises(ValueError):
        b.build_l3(stats, 0.4)


def _pred_df(rows):
    return pd.DataFrame(rows, columns=["dataset", "prediction", "correct"])


def test_audit_flags_grader_verdicts_but_not_real_answers_or_easy_datasets():
    rng = np.random.default_rng(0)
    verdict = [("V", "A", 1)] * 200 + [("V", "B", 0)] * 600 + [("V", "C", 0)] * 100          # A <-> correct: a leak
    letters = [("M", rng.choice(list("ABCD")), int(rng.random() < 0.7)) for _ in range(900)]   # real choice letters
    easy = [("E", rng.choice(list("ABCD")), int(rng.random() < 0.995)) for _ in range(900)]    # 99.5% correct, no relation
    free = [("F", f"answer {i}", i % 2) for i in range(900)]                                    # many distinct values
    assert b.audit_predictions(_pred_df(verdict + letters + easy + free)) == {"V"}


def test_blank_verdict_predictions_and_audit_clean_afterwards():
    df = _pred_df([("V", "A", 1)] * 50 + [("V", "B", 0)] * 150 + [("M", "A", 1), ("M", "B", 0)] * 100)
    out = b.blank_verdict_predictions(df, ["V"])
    assert (out.loc[out.dataset == "V", "prediction"] == "").all() and (out.loc[out.dataset == "M", "prediction"] != "").all()
    assert (df.loc[df.dataset == "V", "prediction"] != "").all()                      # input untouched
    assert b.audit_predictions(out[out.dataset == "V"]) == set()
