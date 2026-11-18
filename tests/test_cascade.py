import numpy as np
import pytest

from src import cascade as cs


def small():
    # 4 queries, 3 rungs
    P = np.array([[0.9, 0.9, 0.9], [0.4, 0.8, 0.9], [0.1, 0.2, 0.9], [0.1, 0.1, 0.1]])
    C = np.array([[1, 1, 1], [0, 1, 1], [0, 0, 1], [0, 0, 0]], float)
    cost = np.array([[1.0, 10.0, 100.0]] * 4)
    return P, C, cost


@pytest.mark.parametrize("mode", ["qo", "qa"])
def test_tau_zero_accepts_rung_one(mode):
    P, C, cost = small()
    r = cs.simulate(P, C, cost, mode, [0.0]).iloc[0]
    assert r["acc"] == C[:, 0].mean()
    assert r["cost"] == pytest.approx(cost[:, 0].mean())
    assert r["mean_rung"] == 0


@pytest.mark.parametrize("mode", ["qo", "qa"])
def test_tau_above_one_reaches_last_rung(mode):
    P, C, cost = small()
    r = cs.simulate(P, C, cost, mode, [1.01]).iloc[0]
    assert r["mean_rung"] == 2
    assert r["acc"] == C[:, -1].mean()
    want = cost[:, -1].mean() if mode == "qo" else cost.sum(axis=1).mean()
    assert r["cost"] == pytest.approx(want)


def test_qo_pays_accepted_only_qa_pays_cumulative():
    P, C, cost = small()
    # tau = 0.5: q0 -> rung0, q1 -> rung1, q2 -> rung2 (last), q3 -> rung2 (last)
    qo = cs.simulate(P, C, cost, "qo", [0.5]).iloc[0]
    qa = cs.simulate(P, C, cost, "qa", [0.5]).iloc[0]
    assert qo["cost"] == pytest.approx((1 + 10 + 100 + 100) / 4)
    assert qa["cost"] == pytest.approx((1 + 11 + 111 + 111) / 4)
    assert qo["acc"] == qa["acc"] == pytest.approx((1 + 1 + 1 + 0) / 4)


def test_router_cost_counts_scored_rungs_only_and_flag_turns_it_off():
    P, C, cost = small()
    rc = np.full_like(cost, 0.5)
    r = cs.simulate(P, C, cost, "qo", [0.5], router_cost=rc).iloc[0]
    # scored rungs: q0:1, q1:2, q2:2 (last never scored), q3:2  -> 7/4 * 0.5
    assert r["router_cost"] == pytest.approx(0.5 * 7 / 4)
    off = cs.simulate(P, C, cost, "qo", [0.5], router_cost=rc, include_router_cost=False).iloc[0]
    assert off["router_cost"] == 0 and off["cost"] == pytest.approx(r["cost"] - r["router_cost"])


def test_nan_scores_rejected():
    P, C, cost = small()
    P[0, 0] = np.nan
    with pytest.raises(ValueError):
        cs.simulate(P, C, cost, "qo", [0.5])


def test_weights_uniform_equals_unweighted():
    P, C, cost = small()
    a = cs.simulate(P, C, cost, "qa", [0.3, 0.5]).drop(columns="tau")
    b = cs.simulate(P, C, cost, "qa", [0.3, 0.5], w=np.full(4, 2.5)).drop(columns="tau")
    assert np.allclose(a.to_numpy(), b.to_numpy())


def test_tau_grid_has_endpoints_and_unique_scores():
    P, _, _ = small()
    g = cs.tau_grid(P)
    assert g[0] == 0 and g[-1] > 1 and 0.4 in g and np.all(np.diff(g) > 0)


@pytest.mark.parametrize("mode", ["qo", "qa"])
def test_oracle_never_worse_than_best_single(make_ladder, mode):
    P, C, cost = make_ladder()
    bs, orc = cs.best_single(C, cost), cs.oracle_point(C, cost, mode)
    assert orc["acc"] >= bs["acc"]
    assert orc["acc"] == pytest.approx(C.any(axis=1).mean())


@pytest.mark.parametrize("mode", ["qo", "qa"])
def test_no_router_beats_oracle_frontier(make_ladder, mode):
    P, C, cost = make_ladder(seed=3)
    front = cs.oracle_frontier(C, cost, mode)
    sim = cs.simulate(P, C, cost, mode, cs.tau_grid(P))
    bound = np.interp(sim["cost"], front["cost"], front["acc"])
    assert (sim["acc"] <= bound + 1e-9).all()
    # random policy also under the frontier
    rnd = cs.random_curve(C, cost, mode)
    assert (rnd["acc"] <= np.interp(rnd["cost"], front["cost"], front["acc"]) + 1e-9).all()


def test_oracle_point_is_on_frontier(make_ladder):
    _, C, cost = make_ladder()
    front = cs.oracle_frontier(C, cost, "qo")
    o = cs.oracle_point(C, cost, "qo")
    assert np.interp(o["cost"], front["cost"], front["acc"]) == pytest.approx(o["acc"], abs=1e-9)


def test_random_curve_endpoints(make_ladder):
    _, C, cost = make_ladder()
    r = cs.random_curve(C, cost, "qo")
    assert r.iloc[0]["acc"] == pytest.approx(C[:, -1].mean()) and r.iloc[-1]["acc"] == pytest.approx(C[:, 0].mean())
    assert r.iloc[-1]["cost"] == pytest.approx(cost[:, 0].mean())


def test_norm_bounds():
    _, C, cost = small()
    assert cs.norm_bounds(C, cost, "qo", 2) == (1.0, 100.0)
    assert cs.norm_bounds(C, cost, "qa", 2) == (1.0, 111.0)
