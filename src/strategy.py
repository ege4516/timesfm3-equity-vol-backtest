"""Signal rules, volatility targeting and one accounting engine shared by every strategy.

Timing: the signal for origin o uses data up to the close of day o.
  * next_open (default): the trade executes at the open of o+1. The overnight gap
    (close o -> open o+1) still accrues to the old position.
  * close: the trade executes at the close of o (common, slightly optimistic: VIX closes
    15 minutes after the stock).
Costs are charged per side on |delta weight| at execution. Buy & hold runs through the
same engine, over the same dates, paying one entry cost.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .metrics import TRADING_DAYS, perf_stats

EXECUTIONS = ("next_open", "close")


def expanding_threshold(widths: np.ndarray, pct: float, min_history: int) -> np.ndarray:
    """Band-width threshold for window k from windows 0..k-1 only (NaN during warm-up).

    pct >= 1 disables the uncertainty filter (threshold = +inf after warm-up).
    """
    widths = np.asarray(widths, dtype=float)
    thr = np.full(len(widths), np.nan)
    for k in range(min_history, len(widths)):
        thr[k] = np.inf if pct >= 1.0 else np.quantile(widths[:k], pct)
    return thr


def fixed_threshold(n: int, value: float, min_history: int) -> np.ndarray:
    thr = np.full(n, float(value))
    thr[:min_history] = np.nan
    return thr


def signal_weights(median: np.ndarray, width: np.ndarray, thr: np.ndarray, min_edge: float = 0.0) -> np.ndarray:
    """Long (1) when the median cumulative return beats min_edge and the band is narrow enough."""
    with np.errstate(invalid="ignore"):
        long = (np.asarray(median) > min_edge) & (np.asarray(width) < thr)
    return np.where(np.isnan(thr), 0.0, long.astype(float))


def vol_target_weights(sigma_5d: np.ndarray, target_annual: float, horizon: int, max_leverage: float = 1.0) -> np.ndarray:
    """Scale exposure so the forecast horizon volatility hits the annual target."""
    target = target_annual * np.sqrt(horizon / TRADING_DAYS)
    sigma = np.maximum(np.asarray(sigma_5d, dtype=float), 1e-8)
    return np.clip(target / sigma, 0.0, max_leverage)


def simulate(
    close: np.ndarray,
    open_: np.ndarray,
    dates: pd.DatetimeIndex,
    decision_pos: np.ndarray,
    weights: np.ndarray,
    end_pos: int,
    execution: str = "next_open",
    cost_bps: float = 10.0,
) -> pd.DataFrame:
    """Daily P&L of a target-weight schedule. Weight before the first decision is 0."""
    if execution not in EXECUTIONS:
        raise ValueError(f"execution must be one of {EXECUTIONS}")
    close = np.asarray(close, dtype=float)
    open_ = np.asarray(open_, dtype=float)
    decision_pos = np.asarray(decision_pos, dtype=np.int64)
    weights = np.asarray(weights, dtype=float)
    c = cost_bps / 1e4

    exec_pos = decision_pos + (1 if execution == "next_open" else 0)
    if exec_pos[-1] > end_pos or exec_pos[0] < 1:
        raise ValueError("decision schedule does not fit inside the price history")
    days = np.arange(exec_pos[0], end_pos + 1)
    k = np.searchsorted(exec_pos, days, side="right") - 1  # last execution at or before the day
    w_cur = weights[k]
    w_prev = np.where(k >= 1, weights[np.maximum(k - 1, 0)], 0.0)
    is_exec = exec_pos[k] == days
    dw = np.where(is_exec, np.abs(w_cur - w_prev), 0.0)
    r_cc = close[days] / close[days - 1] - 1.0

    if execution == "close":
        held = np.where(is_exec, w_prev, w_cur)  # the switch happens at the day's close
        net = (1.0 + held * r_cc) * (1.0 - c * dw) - 1.0
    else:
        gap = open_[days] / close[days - 1] - 1.0
        intraday = close[days] / open_[days] - 1.0
        net_exec = (1.0 + w_prev * gap) * (1.0 - c * dw) * (1.0 + w_cur * intraday) - 1.0
        net = np.where(is_exec, net_exec, w_cur * r_cc)

    return pd.DataFrame(
        {"weight": w_cur, "net_ret": net, "cost": c * dw, "turnover": dw, "equity": np.cumprod(1.0 + net)},
        index=dates[days],
    )


@dataclass
class StrategyResult:
    name: str
    weights: np.ndarray  # per decision (after warm-up)
    daily: pd.DataFrame
    stats: dict


def run_strategy(
    name: str,
    features: pd.DataFrame,
    origins: np.ndarray,
    weights: np.ndarray,
    end_pos: int,
    execution: str,
    cost_bps: float,
    realized_cum: np.ndarray | None = None,
) -> StrategyResult:
    daily = simulate(features["close"].to_numpy(), features["open"].to_numpy(), features.index,
                     origins, weights, end_pos, execution, cost_bps)
    stats = perf_stats(daily)
    if realized_cum is not None:
        invested = weights > 0
        stats["invested_windows"] = int(invested.sum())
        stats["invested_hit_rate"] = float(np.mean(realized_cum[invested] > 0)) if invested.any() else float("nan")
    return StrategyResult(name, weights, daily, stats)
