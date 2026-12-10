"""Significance tests on cases with known answers."""

from __future__ import annotations

import numpy as np

from src.stats_tests import (
    binomial_greater,
    christoffersen,
    diebold_mariano,
    holm,
    kupiec_pof,
    sharpe_bootstrap,
    stationary_bootstrap_indices,
)


def test_binomial():
    res = binomial_greater(60, 100, 0.5)
    assert 0.02 < res["p_value"] < 0.035
    assert binomial_greater(50, 100, 0.5)["p_value"] > 0.4


def test_kupiec():
    nominal = np.zeros(200, dtype=bool)
    nominal[::10] = True  # exactly 10%
    assert kupiec_pof(nominal, 0.10)["p_value"] > 0.99
    bad = np.zeros(200, dtype=bool)
    bad[:60] = True  # 30%
    assert kupiec_pof(bad, 0.10)["p_value"] < 0.001


def test_christoffersen_detects_clustering():
    iid = np.random.default_rng(3).random(500) < 0.10
    clustered = np.zeros(200, dtype=bool)
    clustered[50:70] = True
    assert christoffersen(iid, 0.10)["ind"]["p_value"] > 0.05
    assert christoffersen(clustered, 0.10)["ind"]["p_value"] < 0.001


def test_diebold_mariano():
    rng = np.random.default_rng(0)
    base = rng.random(300)
    worse = base + 0.1 + rng.normal(0, 0.05, 300)
    res = diebold_mariano(worse, base)
    assert res["stat"] > 5 and res["p_value"] < 1e-6
    flipped = diebold_mariano(base, worse)
    np.testing.assert_allclose(flipped["stat"], -res["stat"])
    assert diebold_mariano(base, base)["p_value"] == 1.0


def test_stationary_bootstrap():
    rng = np.random.default_rng(0)
    idx = stationary_bootstrap_indices(1000, 10.0, rng)
    assert len(idx) == 1000 and idx.min() >= 0 and idx.max() < 1000
    run_breaks = np.sum(np.diff(idx) != 1)
    assert 50 < run_breaks < 160  # ~1000 / 10 blocks
    r = rng.normal(0.0005, 0.01, 500)
    res = sharpe_bootstrap(r, r, reps=200)
    assert res["diff"] == 0.0 and res["ci_low"] <= 0.0 <= res["ci_high"]


def test_holm():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    np.testing.assert_allclose([adj["a"], adj["c"], adj["b"]], [0.03, 0.06, 0.06])
