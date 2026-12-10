"""Accounting engine: costs, execution timing and vol-target caps on hand-made price paths."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.strategy import signal_weights, simulate, vol_target_weights

DATES = pd.bdate_range("2024-01-01", periods=12)


def test_round_trip_costs_twice_ten_bps():
    flat = np.full(12, 100.0)
    daily = simulate(flat, flat, DATES, np.array([1, 6]), np.array([1.0, 0.0]), end_pos=11,
                     execution="close", cost_bps=10)
    np.testing.assert_allclose(daily["equity"].iloc[-1], (1 - 0.001) ** 2)
    assert daily["turnover"].sum() == 2.0


def test_buy_and_hold_pays_one_entry_cost():
    flat = np.full(12, 100.0)
    daily = simulate(flat, flat, DATES, np.array([1, 6]), np.array([1.0, 1.0]), end_pos=11,
                     execution="next_open", cost_bps=10)
    np.testing.assert_allclose(daily["equity"].iloc[-1], 1 - 0.001)


def test_next_open_vs_close_timing():
    close = np.array([100.0, 110.0, 121.0])
    open_ = np.array([100.0, 105.0, 115.5])
    dates = DATES[:3]
    # Decision at the close of day 0, executed at the open of day 1: the gap 100 -> 105 is missed.
    nxt = simulate(close, open_, dates, np.array([0]), np.array([1.0]), end_pos=2, execution="next_open", cost_bps=10)
    np.testing.assert_allclose(nxt["equity"].iloc[-1], 0.999 * (110 / 105) * 1.1)
    # Executed at the close of day 0: captures both close-to-close moves.
    with pytest.raises(ValueError):  # day 0 has no previous close to measure a return from
        simulate(close, open_, dates, np.array([0]), np.array([1.0]), end_pos=2, execution="close", cost_bps=10)
    cls = simulate(np.concatenate([[100.0], close]), np.concatenate([[100.0], open_]), DATES[:4],
                   np.array([1]), np.array([1.0]), end_pos=3, execution="close", cost_bps=10)
    np.testing.assert_allclose(cls["equity"].iloc[-1], 0.999 * 1.1 * 1.1)


def test_signal_and_vol_target_weights():
    thr = np.array([np.nan, 0.1, 0.1, np.inf])
    w = signal_weights(np.array([0.01, 0.01, -0.01, 0.02]), np.array([0.05, 0.2, 0.05, 5.0]), thr)
    np.testing.assert_array_equal(w, [0.0, 0.0, 0.0, 1.0])
    vt = vol_target_weights(np.array([1e-6, 0.2]), target_annual=0.2, horizon=5, max_leverage=1.0)
    assert vt[0] == 1.0 and 0 < vt[1] < 1.0
