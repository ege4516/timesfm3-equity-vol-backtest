"""Forecast, volatility and strategy metrics. All return-based metrics use log returns.

Pinball loss is computed on the log-return scale rather than on prices: NVDA moved ~10x in
price over the sample, which would make price-space losses dominated by the latest years.
Band coverage is identical in both spaces because exp() is monotone.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import QUANTILE_LEVELS

TRADING_DAYS = 252


# --------------------------------------------------------------------------- forecasts


def pinball(y: np.ndarray, q: np.ndarray, levels: np.ndarray = QUANTILE_LEVELS) -> np.ndarray:
    """Pinball loss averaged over quantile levels. y (...), q (..., 9) -> (...)."""
    diff = np.asarray(y)[..., None] - np.asarray(q)
    return np.maximum(levels * diff, (levels - 1.0) * diff).mean(axis=-1)


def coverage(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    y = np.asarray(y)
    return float(np.mean((y >= lo) & (y <= hi)))


def reliability(y: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Observed frequency of y <= q_tau for each level (ideal: the levels themselves)."""
    y = np.asarray(y).reshape(-1)
    q = np.asarray(q).reshape(-1, q.shape[-1])
    return (y[:, None] <= q).mean(axis=0)


def var_exceedance(y: np.ndarray, q_low: np.ndarray) -> float:
    """Share of outcomes below the lower (p10) band: the VaR exceedance rate (ideal 10%)."""
    return float(np.mean(np.asarray(y) < np.asarray(q_low)))


def directional_accuracy(pred: np.ndarray, real: np.ndarray) -> dict:
    """Hit rate of sign(pred) vs sign(real), ignoring zero predictions."""
    pred = np.asarray(pred, dtype=float)
    real = np.asarray(real, dtype=float)
    mask = pred != 0
    p_up, r_up = pred[mask] > 0, real[mask] > 0
    hits = int((p_up == r_up).sum())
    n = int(mask.sum())
    return {
        "accuracy": hits / n if n else float("nan"),
        "hits": hits,
        "n": n,
        "base_rate_up": float(np.mean(real > 0)),
        "share_pred_up": float(np.mean(p_up)) if n else float("nan"),
        "confusion": {
            "pred_up_real_up": int((p_up & r_up).sum()),
            "pred_up_real_down": int((p_up & ~r_up).sum()),
            "pred_down_real_up": int((~p_up & r_up).sum()),
            "pred_down_real_down": int((~p_up & ~r_up).sum()),
        },
    }


# --------------------------------------------------------------------------- volatility


def qlike(realized_var: np.ndarray, forecast_var: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """QLIKE loss per observation (robust to noise in the realised-variance proxy)."""
    ratio = (np.asarray(realized_var) + eps) / (np.asarray(forecast_var) + eps)
    return ratio - np.log(ratio) - 1.0


def mincer_zarnowitz(realized: np.ndarray, forecast: np.ndarray) -> dict:
    """OLS realized = a + b * forecast. Unbiased and efficient: a = 0, b = 1."""
    x = np.asarray(forecast, dtype=float)
    y = np.asarray(realized, dtype=float)
    b, a = np.polyfit(x, y, 1)
    resid = y - (a + b * x)
    r2 = 1.0 - resid.var() / y.var() if y.var() > 0 else float("nan")
    return {"a": float(a), "b": float(b), "r2": float(r2)}


# --------------------------------------------------------------------------- strategies


def max_drawdown(equity: np.ndarray) -> float:
    equity = np.asarray(equity, dtype=float)
    peak = np.maximum.accumulate(equity)
    return float(np.max(1.0 - equity / peak)) if len(equity) else float("nan")


def sharpe(daily: np.ndarray, periods: int = TRADING_DAYS) -> float:
    daily = np.asarray(daily, dtype=float)
    sd = daily.std(ddof=1)
    return float(np.sqrt(periods) * daily.mean() / sd) if sd > 0 else float("nan")


def sortino(daily: np.ndarray, periods: int = TRADING_DAYS) -> float:
    daily = np.asarray(daily, dtype=float)
    downside = np.sqrt(np.mean(np.minimum(daily, 0.0) ** 2))
    return float(np.sqrt(periods) * daily.mean() / downside) if downside > 0 else float("nan")


def perf_stats(daily: pd.DataFrame, periods: int = TRADING_DAYS) -> dict:
    """Summary statistics for a daily strategy frame with columns net_ret, weight, cost, equity."""
    ret = daily["net_ret"].to_numpy()
    equity = daily["equity"].to_numpy()
    n = len(ret)
    years = n / periods
    total = float(equity[-1] - 1.0)
    cagr = float(equity[-1] ** (1.0 / years) - 1.0) if years > 0 and equity[-1] > 0 else float("nan")
    mdd = max_drawdown(np.concatenate([[1.0], equity]))
    weight = daily["weight"].to_numpy()
    dw = daily["turnover"].to_numpy() if "turnover" in daily else np.zeros(n)
    return {
        "start": str(daily.index[0].date()),
        "end": str(daily.index[-1].date()),
        "days": n,
        "total_return": total,
        "cagr": cagr,
        "ann_vol": float(ret.std(ddof=1) * np.sqrt(periods)),
        "sharpe": sharpe(ret, periods),
        "sortino": sortino(ret, periods),
        "max_drawdown": mdd,
        "calmar": float(cagr / mdd) if mdd > 0 else float("nan"),
        "exposure": float(np.mean(weight > 0)),
        "avg_weight": float(np.mean(weight)),
        "turnover_per_year": float(dw.sum() / years) if years > 0 else float("nan"),
        "rebalances": int((dw > 0).sum()),
        "total_cost": float(daily["cost"].sum()),
    }
