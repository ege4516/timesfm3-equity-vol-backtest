"""Adaptive conformal calibration: no look-ahead, and it repairs mis-sized bands."""

from __future__ import annotations

import numpy as np

from src.calibration import aci_offsets, conformalize

W = 600
ORIGINS = np.arange(W) * 5 + 300
KNOWN_AT = ORIGINS + 5  # target end: known exactly at the next origin


def test_offsets_only_use_outcomes_known_at_the_origin():
    rng = np.random.default_rng(0)
    scores = rng.normal(size=W)
    d1, act1, a1 = aci_offsets(scores, ORIGINS, KNOWN_AT, warmup=20)
    scores2 = scores.copy()
    scores2[120:] = 100.0  # outcomes from window 120 on are not known before origin 121
    d2, act2, a2 = aci_offsets(scores2, ORIGINS, KNOWN_AT, warmup=20)
    np.testing.assert_array_equal(d1[:121], d2[:121])
    np.testing.assert_array_equal(a1[:121], a2[:121])
    assert not act1[:20].any() and act1[20:].all()


def test_unknown_outcomes_are_not_used_when_horizon_exceeds_step():
    rng = np.random.default_rng(1)
    scores = rng.normal(size=W)
    known_late = ORIGINS + 15  # each outcome arrives three origins later
    d1, _, _ = aci_offsets(scores, ORIGINS, known_late, warmup=20)
    scores2 = scores.copy()
    scores2[100:] = 50.0
    d2, _, _ = aci_offsets(scores2, ORIGINS, known_late, warmup=20)
    np.testing.assert_array_equal(d1[:103], d2[:103])  # window 100 is first used at origin 103


def _band_coverage(half_width: float, seed: int = 2):
    rng = np.random.default_rng(seed)
    y = rng.normal(size=(W, 1))
    lo = np.full((W, 1), -half_width)
    hi = np.full((W, 1), half_width)
    cal = conformalize(y, lo, hi, ORIGINS, KNOWN_AT, alpha=0.10, gamma=0.005, window=100, warmup=20)
    act = cal["active"]
    inside = (y[act, 0] >= cal["lo"][act, 0]) & (y[act, 0] <= cal["hi"][act, 0])
    below = y[act, 0] < cal["lo"][act, 0]
    return inside.mean(), below.mean()


def test_too_narrow_band_is_widened_to_target():
    cov, below = _band_coverage(0.5)  # raw coverage ~38%
    assert abs(cov - 0.80) < 0.06
    assert abs(below - 0.10) < 0.04


def test_too_wide_band_is_narrowed_to_target():
    cov, below = _band_coverage(3.0)  # raw coverage ~99.7%
    assert abs(cov - 0.80) < 0.06
    assert abs(below - 0.10) < 0.04
