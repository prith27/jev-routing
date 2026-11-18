import numpy as np
import pytest

from src import calibrate as cal
from src import metrics as mt


def _overconfident(n=4000, T_true=3.0, seed=0):
    """Scores that are too extreme by a factor T_true: true logit z, reported logit T_true * z."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 1.2, n)
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(float)
    p = 1 / (1 + np.exp(-T_true * z))
    return p, y


def test_temperature_one_is_identity_up_to_clipping():
    p = np.array([0.001, 0.2, 0.5, 0.9, 0.999])
    assert np.allclose(cal.apply_temperature(p, 1.0), p, atol=1e-9)
    assert np.allclose(cal.apply_temperature([0.0, 1.0], 1.0), [cal.CLIP, 1 - cal.CLIP])      # clipped, never 0 or 1


def test_temperature_scaling_leaves_auroc_unchanged_and_ranking_intact():
    p, y = _overconfident()
    p = np.clip(p, cal.CLIP, 1 - cal.CLIP)          # scorers already clip into this range, so the map sees no new ties
    for T in (0.3, 1.0, 2.5, 9.0):
        q = cal.apply_temperature(p, T)
        assert mt.auroc(q, y) == pytest.approx(mt.auroc(p, y), abs=1e-12)
        assert np.array_equal(np.argsort(p, kind="stable"), np.argsort(q, kind="stable"))


def test_fit_recovers_the_true_temperature_and_cuts_calibration_error():
    p, y = _overconfident(T_true=3.0)
    T = cal.fit_temperature(p, y)
    assert 2.5 < T < 3.5
    assert mt.ece(cal.apply_temperature(p, T), y) < mt.ece(p, y) * 0.5


def test_fit_is_near_one_for_calibrated_scores_and_handles_edge_cases():
    p, y = _overconfident(T_true=1.0)
    assert 0.85 < cal.fit_temperature(p, y) < 1.2
    assert cal.fit_temperature([0.3, 0.7], [1, 1]) == 1.0                                  # single class: nothing to fit
    pn = np.r_[p, np.nan]; yn = np.r_[y, 1.0]
    assert cal.fit_temperature(pn, yn) == pytest.approx(cal.fit_temperature(p, y), abs=1e-6)   # NaN pairs dropped
    w = np.ones(len(p))
    assert cal.fit_temperature(p, y, w) == pytest.approx(cal.fit_temperature(p, y), abs=1e-4)


def test_underconfident_scores_get_a_temperature_below_one():
    p, y = _overconfident(T_true=0.4)
    assert cal.fit_temperature(p, y) < 0.6
