"""Classical baselines on exactly the same windows as TimesFM (each uses only its own context).

ewma       RiskMetrics EWMA volatility (lambda = 0.94), zero median, normal quantiles.
rw_histvol Random walk: zero median, normal quantiles from the context's sample std.
hist_sim   Historical simulation: empirical quantiles of daily returns and of overlapping
           h-day sums inside the context (no distributional assumption).
Also returns sigma_5d (h-day volatility forecast) for the volatility comparison.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.stats import norm

from .config import QUANTILE_LEVELS

Z = norm.ppf(QUANTILE_LEVELS)
BASELINES = ("ewma", "rw_histvol", "hist_sim")


def ewma_sigma(returns: np.ndarray, lam: float = 0.94, init: int = 20) -> np.ndarray:
    """Daily EWMA volatility at the end of each context. returns: (W, L) -> (W,)."""
    r = np.asarray(returns, dtype=np.float64)
    var = np.mean(r[:, :init] ** 2, axis=1)
    for t in range(init, r.shape[1]):
        var = lam * var + (1.0 - lam) * r[:, t] ** 2
    return np.sqrt(var)


def _normal(sigma_daily: np.ndarray, horizon: int) -> dict:
    steps = np.arange(1, horizon + 1)
    ret_q = np.broadcast_to(sigma_daily[:, None, None] * Z[None, None, :],
                            (len(sigma_daily), horizon, len(Z))).copy()
    cum_q = sigma_daily[:, None, None] * np.sqrt(steps)[None, :, None] * Z[None, None, :]
    return {"ret_q": ret_q, "cum_q": cum_q, "sigma_h": sigma_daily * np.sqrt(horizon)}


def baseline_forecasts(contexts: np.ndarray, horizon: int) -> dict[str, dict]:
    """contexts: (W, 2, L) window contexts; row 0 holds the daily log returns."""
    r = np.asarray(contexts[:, 0, :], dtype=np.float64)
    out = {
        "ewma": _normal(ewma_sigma(r), horizon),
        "rw_histvol": _normal(r.std(axis=1, ddof=1), horizon),
    }
    daily_q = np.moveaxis(np.quantile(r, QUANTILE_LEVELS, axis=1), 0, -1)  # (W, 9)
    cum_q = np.empty((r.shape[0], horizon, len(QUANTILE_LEVELS)))
    for h in range(1, horizon + 1):
        sums = sliding_window_view(r, h, axis=1).sum(axis=-1)  # overlapping h-day sums
        cum_q[:, h - 1] = np.moveaxis(np.quantile(sums, QUANTILE_LEVELS, axis=1), 0, -1)
    sums_h = sliding_window_view(r, horizon, axis=1).sum(axis=-1)
    out["hist_sim"] = {
        "ret_q": np.repeat(daily_q[:, None, :], horizon, axis=1),
        "cum_q": cum_q,
        "sigma_h": sums_h.std(axis=1, ddof=1),
    }
    return out
