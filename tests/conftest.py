import numpy as np
import pytest


@pytest.fixture
def make_ladder():
    """Synthetic ladder: later rungs cost more and are right more often; P is informative with noise."""
    def _make(n=800, K=3, seed=0, signal=2.0):
        rng = np.random.default_rng(seed)
        difficulty = rng.random(n)
        base_cost = np.array([0.001 * 6 ** k for k in range(K)])
        skill = np.linspace(0.35, 0.8, K)
        C = (difficulty[:, None] < skill[None, :] + 0.15 * rng.standard_normal((n, K))).astype(float)
        cost = base_cost[None, :] * (0.8 + 0.4 * rng.random((n, K)))
        logit = signal * (C - 0.5) + rng.standard_normal((n, K))
        P = 1 / (1 + np.exp(-logit))
        return P, C, cost
    return _make
