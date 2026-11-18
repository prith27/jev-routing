import numpy as np

from src.bootstrap import bootstrap_ci, group_masks


def test_bootstrap_ci_covers_mean_and_is_seeded():
    x = np.random.default_rng(0).normal(5.0, 1.0, 400)
    f = lambda idx: {"mean": float(x[idx].mean())}
    a = bootstrap_ci(f, len(x), n_boot=300, seed=7)
    b = bootstrap_ci(f, len(x), n_boot=300, seed=7)
    assert a == b
    p, lo, hi = a["mean"]
    assert lo < p < hi and hi - lo < 0.4 and p == x.mean()


def test_bootstrap_ignores_nan_resamples():
    f = lambda idx: {"m": float("nan") if idx[0] == 0 and idx[1] == 0 else 1.0}
    out = bootstrap_ci(f, 5, n_boot=50, seed=0)
    assert out["m"][1] == 1.0


def test_group_masks():
    m = group_masks(np.array(["hard", "regular", "hard"]))
    assert m["hard"].sum() == 2 and m["regular"].sum() == 1 and m["all_raw"].all()
