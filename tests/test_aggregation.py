"""Per-step -> cumulative quantile aggregation against the analytic iid-normal answer."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from src.aggregation import aggregate, price_band
from src.config import QUANTILE_LEVELS

MU, SIGMA, H = 0.001, 0.02, 5
Z = norm.ppf(QUANTILE_LEVELS)


def _normal_steps(w: int = 3) -> np.ndarray:
    return np.broadcast_to(MU + SIGMA * Z, (w, H, 9)).copy()


def _expected(h: int) -> np.ndarray:
    return h * MU + np.sqrt(h) * SIGMA * Z


def test_mc_recovers_sum_of_iid_normals():
    cum = aggregate(_normal_steps(), method="mc", n=200_000, seed=0)
    assert cum.shape == (3, H, 9)
    for h in (1, 3, 5):
        np.testing.assert_allclose(cum[:, h - 1], np.broadcast_to(_expected(h), (3, 9)), atol=2e-3)


def test_gaussian_is_exact_for_normal_steps():
    cum = aggregate(_normal_steps(), method="gaussian")
    np.testing.assert_allclose(cum[0, -1], _expected(H), atol=1e-12)


def test_naive_sum_overstates_the_band():
    naive = aggregate(_normal_steps(), method="naive")
    mc = aggregate(_normal_steps(), method="mc", n=50_000)
    naive_width = naive[0, -1, 8] - naive[0, -1, 0]
    mc_width = mc[0, -1, 8] - mc[0, -1, 0]
    assert naive_width > 2.0 * mc_width  # sqrt(5) ~ 2.24 times wider for iid steps


def test_mc_keeps_skew_and_order():
    steps = _normal_steps(1)
    steps[..., 5:] += np.linspace(0.0, 0.02, 4)  # fatter upper side
    cum = aggregate(steps, method="mc", n=50_000)
    assert (np.diff(cum, axis=-1) >= 0).all()
    assert (cum[0, -1, 8] - cum[0, -1, 4]) > (cum[0, -1, 4] - cum[0, -1, 0])


def test_price_band():
    cum = np.zeros((2, H, 9))
    cum[..., 8] = np.log(1.1)
    band = price_band(np.array([100.0, 50.0]), cum)
    np.testing.assert_allclose(band[0, 0, 8], 110.0)
    np.testing.assert_allclose(band[1, 0, 4], 50.0)
