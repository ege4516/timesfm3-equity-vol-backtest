"""Offline fixtures: synthetic market data (no network) and a spy forecaster."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.model import MockForecaster


def _ohlcv(dates: pd.DatetimeIndex, close: np.ndarray, rng: np.random.Generator, base_volume: float) -> pd.DataFrame:
    prev = np.concatenate([[close[0]], close[:-1]])
    open_ = prev * np.exp(rng.normal(0, 0.004, len(close)))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.004, len(close))))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.004, len(close))))
    volume = rng.lognormal(np.log(base_volume), 0.3, len(close))
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
                        index=pd.DatetimeIndex(dates, name="date"))


def make_raw(n: int = 900, seed: int = 0, start: str = "2019-01-02") -> dict[str, pd.DataFrame]:
    """Stock with clustered volatility plus VIX, a 10y yield with bond-holiday gaps, and SPY."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n)
    log_vol = np.zeros(n)
    for t in range(1, n):
        log_vol[t] = 0.97 * log_vol[t - 1] + rng.normal(0, 0.12)
    sigma = 0.018 * np.exp(log_vol)
    market = rng.normal(0.0003, 0.01, n)
    ret = 0.0004 + 0.8 * market + sigma * rng.standard_normal(n)
    stock = _ohlcv(dates, 100 * np.exp(np.cumsum(ret)), rng, 5e7)
    spy = _ohlcv(dates, 300 * np.exp(np.cumsum(market)), rng, 8e7)

    vix_log = np.zeros(n)
    for t in range(1, n):
        vix_log[t] = 0.95 * vix_log[t - 1] - 2.0 * market[t] + rng.normal(0, 0.04)
    vix = _ohlcv(dates, 18 * np.exp(vix_log), rng, 1.0)

    tnx_level = 2.5 + np.cumsum(rng.normal(0, 0.03, n))
    gap_idx = rng.choice(np.arange(20, n - 20), size=12, replace=False)  # bond-market holidays
    keep = np.ones(n, dtype=bool)
    keep[gap_idx] = False
    tnx = _ohlcv(dates[keep], tnx_level[keep], rng, 1.0)
    return {"stock": stock, "vix": vix, "tnx": tnx, "spy": spy}


def perturb_after(raw: dict[str, pd.DataFrame], cut: pd.Timestamp, seed: int = 1) -> dict[str, pd.DataFrame]:
    """Scramble every value strictly after `cut` (prices and volume) in every series."""
    rng = np.random.default_rng(seed)
    out = {}
    for key, df in raw.items():
        df = df.copy()
        later = df.index > cut
        m = int(later.sum())
        factor = np.exp(rng.normal(0, 0.08, m))
        for col in ("Open", "High", "Low", "Close"):
            df.loc[later, col] = df.loc[later, col].to_numpy() * factor
        df.loc[later, "Volume"] = df.loc[later, "Volume"].to_numpy() * np.exp(rng.normal(0, 1.0, m))
        out[key] = df
    return out


class SpyForecaster(MockForecaster):
    """Mock forecaster that records exactly what it was given."""

    name = "spy"

    def __init__(self):
        super().__init__()
        self.calls: list[dict] = []

    def predict(self, contexts, horizon, past_only_covariates=None, past_future_covariates=None,
                univariate=False, symmetric=False):
        copy = lambda xs: None if xs is None else [np.array(x, copy=True) for x in xs]  # noqa: E731
        self.calls.append({
            "contexts": copy(contexts),
            "past_only": copy(past_only_covariates),
            "past_future": copy(past_future_covariates),
            "horizon": horizon,
            "univariate": univariate,
        })
        return super().predict(contexts, horizon, past_only_covariates, past_future_covariates, univariate, symmetric)


@pytest.fixture
def raw():
    return make_raw()


@pytest.fixture
def spy():
    return SpyForecaster()
