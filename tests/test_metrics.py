"""Metric functions against hand-computed values."""

from __future__ import annotations

import numpy as np

from src.config import QUANTILE_LEVELS
from src.metrics import (
    coverage,
    directional_accuracy,
    max_drawdown,
    mincer_zarnowitz,
    pinball,
    qlike,
    reliability,
    sharpe,
    var_exceedance,
)


def test_pinball_known_values():
    q = np.zeros(9)
    assert pinball(0.0, q) == 0.0
    np.testing.assert_allclose(pinball(1.0, q), QUANTILE_LEVELS.mean())  # tau * 1
    np.testing.assert_allclose(pinball(-1.0, q), (1 - QUANTILE_LEVELS).mean())


def test_coverage_reliability_var():
    y = np.array([0.0, 1.0, 2.0, 3.0])
    assert coverage(y, np.full(4, 0.5), np.full(4, 2.5)) == 0.5
    assert var_exceedance(y, np.full(4, 0.5)) == 0.25
    q = np.tile(np.linspace(-1, 1, 9), (4, 1))
    rel = reliability(np.array([-2.0, -2.0, 2.0, 2.0]), q)
    np.testing.assert_allclose(rel, 0.5)


def test_directional_accuracy():
    res = directional_accuracy(np.array([1, -1, 1, 0]), np.array([0.5, -0.2, -0.1, 0.3]))
    assert res["n"] == 3 and res["hits"] == 2
    assert res["base_rate_up"] == 0.5
    assert res["confusion"]["pred_up_real_down"] == 1


def test_drawdown_sharpe():
    assert max_drawdown(np.array([1.0, 1.2, 0.9, 1.1])) == 0.25
    daily = np.array([0.01, -0.005, 0.01, -0.005])
    expected = np.sqrt(252) * daily.mean() / daily.std(ddof=1)
    np.testing.assert_allclose(sharpe(daily), expected)
    assert np.isnan(sharpe(np.zeros(5)))


def test_vol_losses():
    np.testing.assert_allclose(qlike(np.array([1.0]), np.array([1.0])), 0.0, atol=1e-9)
    assert qlike(np.array([2.0]), np.array([1.0]))[0] > 0
    x = np.linspace(0.1, 1.0, 20)
    mz = mincer_zarnowitz(2.0 + 3.0 * x, x)
    np.testing.assert_allclose([mz["a"], mz["b"], mz["r2"]], [2.0, 3.0, 1.0], atol=1e-9)
