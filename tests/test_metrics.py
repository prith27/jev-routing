import numpy as np
import pandas as pd
import pytest

from src import cascade as cs
from src import metrics as mt
from src.scorers.flat import flat_scores


def test_auroc_perfect_and_constant():
    y = np.array([0, 0, 1, 1, 1, 0])
    assert mt.auroc(np.where(y == 1, 0.9, 0.1), y) == 1.0
    assert mt.auroc(np.full(6, 0.5), y) == 0.5
    assert np.isnan(mt.auroc([0.1, 0.2], [1, 1]))


def test_ece_calibrated_near_zero_and_miscalibrated_large():
    rng = np.random.default_rng(0)
    p = rng.random(200_000)
    y = (rng.random(200_000) < p).astype(float)
    assert mt.ece(p, y) < 0.01
    assert mt.ece(p, y, adaptive=True) < 0.01
    assert mt.ece(np.full(100, 1.0), np.zeros(100)) == pytest.approx(1.0)
    assert mt.ece(np.full(100, 0.5), np.r_[np.ones(50), np.zeros(50)]) == pytest.approx(0.0)


def test_overconfident_sorter_has_perfect_auroc_bad_ece():
    # the "Router B" of HLD 2.3
    p = np.array([0.99, 0.98, 0.95, 0.94])
    y = np.array([1, 1, 0, 0])
    assert mt.auroc(p, y) == 1.0 and mt.ece(p, y) > 0.4


def test_brier():
    assert mt.brier([1, 0], [1, 0]) == 0 and mt.brier([0.5, 0.5], [1, 0]) == 0.25


def test_reliability_bins_partition_the_data():
    rng = np.random.default_rng(1)
    p = rng.random(1000)
    y = (rng.random(1000) < 0.5).astype(float)
    r = mt.reliability(p, y, 15)
    assert r["n"].sum() == 1000
    assert mt.reliability(np.array([0.0, 1.0]), np.array([0, 1]), 15)["n"].sum() == 2   # edges land in a bin


def test_weights_change_ece_consistently():
    p = np.array([0.9, 0.9, 0.1, 0.1])
    y = np.array([1, 0, 0, 0])
    assert mt.ece(p, y, w=np.ones(4)) == pytest.approx(mt.ece(p, y))
    assert mt.ece(p, y, w=np.array([1, 1, 1e-9, 1e-9])) == pytest.approx(0.4, abs=1e-6)


def test_confidence_metrics_keys(make_ladder):
    P, C, _ = make_ladder()
    m = mt.confidence_metrics(P, C)
    assert {"ece", "ece_adaptive", "brier", "auroc", "auroc_rung1", "auroc_rung3", "auroc_within_rung_mean"} <= set(m)
    assert m["auroc_within_rung_mean"] > 0.6


@pytest.mark.parametrize("mode", ["qo", "qa"])
def test_informative_router_beats_flat_and_stays_under_oracle(make_ladder, mode):
    P, C, cost = make_ladder(seed=5)
    good = mt.routing_metrics(P, C, cost, mode)
    flat_P = np.tile(C.mean(axis=0), (len(C), 1))
    flat = mt.routing_metrics(flat_P, C, cost, mode)
    assert good["curve_auc"] > flat["curve_auc"]
    assert good["gap_to_oracle"] >= 0 and flat["gap_to_oracle"] >= 0
    assert good["pareto_distance"] < flat["pareto_distance"]


def test_flat_signal_has_chance_discrimination_within_rung(make_ladder):
    _, C, _ = make_ladder()
    flat_P = np.tile(C.mean(axis=0), (len(C), 1))
    m = mt.confidence_metrics(flat_P, C)
    assert m["auroc_within_rung_mean"] == 0.5
    assert all(m[f"auroc_rung{k}"] == 0.5 for k in (1, 2, 3))


def test_flat_scorer_output_schema():
    out = pd.DataFrame({"qid": ["a", "a", "b", "b", "c", "c"], "model": ["m1", "m2"] * 3, "correct": [1, 0, 0, 0, 1, 1]})
    qs = pd.DataFrame({"qid": ["a", "b", "c", "d"], "split": ["train", "train", "test", "test"]})
    s = flat_scores(out, qs, ["m1", "m2"], "L2")
    assert list(s.columns) == ["router", "mode", "ladder", "variant", "qid", "model", "p", "cost_usd"]
    assert (s["cost_usd"] == 0).all()
    assert len(s) == 8
    assert s.groupby("model")["p"].nunique().eq(1).all()
    assert s.loc[s.model == "m1", "p"].iloc[0] == pytest.approx(0.5)   # train: a=1, b=0


def test_curve_auc_monotone_in_quality():
    pts_hi = pd.DataFrame({"cost": [1.0, 5.0, 10.0], "acc": [0.3, 0.6, 0.7]})
    pts_lo = pd.DataFrame({"cost": [1.0, 5.0, 10.0], "acc": [0.3, 0.4, 0.7]})
    assert mt.curve_auc(pts_hi, 1.0, 10.0) > mt.curve_auc(pts_lo, 1.0, 10.0)


def test_cost_savings_never_reached_is_nan():
    # Best Single is the middle rung (always right); an uninformative router never reaches its accuracy
    P = np.full((20, 3), 0.5)
    C = np.tile([0, 1, 0], (20, 1)).astype(float)
    cost = np.tile([1.0, 2.0, 3.0], (20, 1))
    r = mt.routing_metrics(P, C, cost, "qo")
    assert r["best_single_acc"] == 1.0
    assert not r["matched_acc_reached"] and np.isnan(r["cost_savings_at_matched_acc"])


def test_router_cost_can_make_savings_negative():
    P = np.full((20, 3), 0.5)
    C = np.tile([0, 0, 1], (20, 1)).astype(float)
    cost = np.tile([1.0, 2.0, 3.0], (20, 1))
    r = mt.routing_metrics(P, C, cost, "qo", router_cost=np.full((20, 3), 5.0))
    assert r["matched_acc_reached"] and r["cost_savings_at_matched_acc"] < 0
    assert np.isnan(r["gain_over_best_single"])      # no point fits within Best Single's cost


def test_threshold_transfer(make_ladder):
    Pv, Cv, costv = make_ladder(seed=1)
    Pt, Ct, costt = make_ladder(seed=2)
    t = mt.threshold_transfer({"P": Pv, "C": Cv, "cost": costv}, {"P": Pt, "C": Ct, "cost": costt}, "qo")
    assert 0 <= t["tau_star"] <= 1.0 + 1e-5
    assert t["fixed_tau"] == 0.5
    assert t["tuned_acc_gap"] == pytest.approx(abs(t["tuned_test_acc"] - t["tuned_val_acc"]))
    assert t["tuned_val_acc"] >= 0


def test_auroc_within_strata_matches_sklearn_and_removes_dataset_signal():
    import numpy as np
    from sklearn.metrics import roc_auc_score
    from src.metrics import _fast_auroc, auroc_within_strata
    rng = np.random.default_rng(0)
    p, y = rng.random(200).round(1), rng.integers(0, 2, 200)        # rounding creates ties
    assert abs(_fast_auroc(p, y) - roc_auc_score(y, p)) < 1e-12
    # a score that is constant within each dataset carries no within-dataset signal, even if datasets differ in accuracy
    ds = np.repeat(["a", "b"], 100)
    C = np.column_stack([np.r_[rng.random(100) < 0.9, rng.random(100) < 0.1]]).astype(float)
    P = np.where(ds == "a", 0.9, 0.1)[:, None]
    assert auroc_within_strata(P, C, ds) == 0.5
    assert roc_auc_score(C.ravel(), P.ravel()) > 0.8                # while pooled AUROC looks strong
