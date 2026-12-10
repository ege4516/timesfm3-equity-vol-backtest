"""Volatility benchmarks and helpers for the pre-registered volatility experiment.

All forecasts are of the h-day realised variance sum_{i=1..h} s2_{o+i}, where s2 is the daily
Garman-Klass-Yang-Zhang variance, made at origin o with information up to the close of o.

HAR (Corsi 2009), direct h-step form, OLS per origin on in-context samples only:
    y_s = b0 + bd s2_s + bw mean(s2_{s-4..s}) + bm mean(s2_{s-21..s}) [+ bx event_s] [+ bv iv_s]
    y_s = sum s2_{s+1..s+h}, using only samples with s + h <= o (fully realised by the origin).
    event_s = 1 if an earnings reaction day falls in s+1..s+h (calendar: known in advance).
    iv_s    = (VIX_s / 100)^2 * h / 252, the VIX-implied h-day variance (HAR-IV style).
"""

from __future__ import annotations

import numpy as np

Z90 = 1.2815515655446004
TRADING_DAYS = 252


def _cumsum0(x: np.ndarray) -> np.ndarray:
    """cs[i] = sum(x[:i]); so sum(x[a..b] inclusive) = cs[b + 1] - cs[a]."""
    return np.concatenate([[0.0], np.cumsum(np.asarray(x, dtype=float))])


def _har_design(cs: np.ndarray, s: np.ndarray) -> list[np.ndarray]:
    var_d = cs[s + 1] - cs[s]
    var_w = (cs[s + 1] - cs[s - 4]) / 5.0
    var_m = (cs[s + 1] - cs[s - 21]) / 22.0
    return [np.ones(len(s)), var_d, var_w, var_m]


def har_forecast(
    var: np.ndarray,
    origins: np.ndarray,
    context_len: int,
    horizon: int,
    events: np.ndarray | None = None,
    vix: np.ndarray | None = None,
    max_train: int | None = None,
    floor_frac: float = 0.1,
) -> np.ndarray:
    """h-day variance forecasts for every origin (HAR, HAR-X with events, HAR-XV with VIX).

    max_train: estimation window in days (default: the context length, for information parity
    with TimesFM). Predictions are floored at floor_frac * h * (22-day mean variance).
    """
    var = np.asarray(var, dtype=float)
    cs = _cumsum0(var)
    ce = _cumsum0(events) if events is not None else None
    window = max_train or context_len
    preds = np.empty(len(origins))
    for k, o in enumerate(np.asarray(origins, dtype=np.int64)):
        if o < 21:
            raise ValueError("HAR needs at least 22 days before the origin")
        lo = max(o - window + 1, 0)
        s = np.arange(max(lo + 21, 21), o - horizon + 1)  # targets s+1..s+h are all <= o
        cols, x0 = _har_design(cs, s), _har_design(cs, np.array([o]))
        if ce is not None:
            cols.append(((ce[s + horizon + 1] - ce[s + 1]) > 0).astype(float))
            x0.append(((ce[np.array([o + horizon + 1])] - ce[np.array([o + 1])]) > 0).astype(float))
        if vix is not None:
            cols.append((vix[s] / 100.0) ** 2 * horizon / TRADING_DAYS)
            x0.append((vix[np.array([o])] / 100.0) ** 2 * horizon / TRADING_DAYS)
        X = np.column_stack(cols)
        y = cs[s + horizon + 1] - cs[s + 1]
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        pred = float((np.column_stack(x0) @ beta)[0])
        monthly = (cs[o + 1] - cs[o - 21]) / 22.0
        preds[k] = max(pred, floor_frac * horizon * monthly)
    return preds


def log_har_forecast(
    var: np.ndarray,
    origins: np.ndarray,
    context_len: int,
    horizon: int,
    events: np.ndarray | None = None,
    vix: np.ndarray | None = None,
    max_train: int | None = None,
    rel_floor: float = 0.05,
) -> np.ndarray:
    """Log-HAR, direct h-step, OLS per origin on in-context samples only (s + h <= o):

        log y_s = b0 + bd log d_s + bw log w_s + bm log m_s [+ bx event_s] [+ bv log iv_s] + u

    The forecast is the log-normal mean exp(x_o b + s^2 / 2), s^2 being the residual variance,
    because QLIKE is minimised by the conditional mean. Daily/weekly components and targets
    are floored at rel_floor times the monthly mean so the logs stay finite on zero-range days.
    """
    var = np.asarray(var, dtype=float)
    cs = _cumsum0(var)
    ce = _cumsum0(events) if events is not None else None
    window = max_train or context_len
    preds = np.empty(len(origins))

    def components(s: np.ndarray) -> list[np.ndarray]:
        _, d, w, m = _har_design(cs, s)
        m = np.maximum(m, 1e-12)
        return [np.ones(len(s)), np.log(np.maximum(d, rel_floor * m)), np.log(np.maximum(w, rel_floor * m)),
                np.log(m)]

    for k, o in enumerate(np.asarray(origins, dtype=np.int64)):
        if o < 21:
            raise ValueError("log-HAR needs at least 22 days before the origin")
        lo = max(o - window + 1, 0)
        s = np.arange(max(lo + 21, 21), o - horizon + 1)
        cols, x0 = components(s), components(np.array([o]))
        if ce is not None:
            cols.append(((ce[s + horizon + 1] - ce[s + 1]) > 0).astype(float))
            x0.append(((ce[np.array([o + horizon + 1])] - ce[np.array([o + 1])]) > 0).astype(float))
        if vix is not None:
            cols.append(np.log((vix[s] / 100.0) ** 2 * horizon / TRADING_DAYS))
            x0.append(np.log((vix[np.array([o])] / 100.0) ** 2 * horizon / TRADING_DAYS))
        X = np.column_stack(cols)
        monthly = np.maximum((cs[s + 1] - cs[s - 21]) / 22.0, 1e-12)
        y = np.log(np.maximum(cs[s + horizon + 1] - cs[s + 1], rel_floor * horizon * monthly))
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        s2 = float(resid @ resid) / max(len(y) - X.shape[1], 1)
        preds[k] = float(np.exp((np.column_stack(x0) @ beta)[0] + 0.5 * s2))
    return preds


def ewma_forecast(var: np.ndarray, origins: np.ndarray, context_len: int, horizon: int,
                  lam: float = 0.94, init: int = 20) -> np.ndarray:
    """RiskMetrics-style EWMA of the daily variance over each context, times h."""
    var = np.asarray(var, dtype=float)
    starts = np.asarray(origins, dtype=np.int64) - context_len + 1
    v = var[starts[:, None] + np.arange(init)[None, :]].mean(axis=1)
    for t in range(init, context_len):
        v = lam * v + (1.0 - lam) * var[starts + t]
    return horizon * v


def lognormal_mean_square(q: np.ndarray) -> np.ndarray:
    """E[X^2] from the 9 deciles of a positive X (here: h-day vol), assuming X is log-normal.

    s = (ln q90 - ln q10) / (2 * 1.2816), E[X^2] = q50^2 * exp(2 s^2). q10 is clipped to at
    least 0.3 * q50 (the RV row can be clamped at zero by make_positive).
    """
    q = np.asarray(q, dtype=float)
    q50 = np.maximum(q[:, 4], 1e-12)
    q10 = np.clip(q[:, 0], 0.3 * q50, q50)
    q90 = np.maximum(q[:, 8], q50)
    s = (np.log(q90) - np.log(q10)) / (2.0 * Z90)
    return q50**2 * np.exp(2.0 * s**2)


def implied_variance(cum_q_h: np.ndarray) -> np.ndarray:
    """h-day variance implied by the p10/p90 of the cumulative return forecast (normal)."""
    cum_q_h = np.asarray(cum_q_h, dtype=float)
    return ((cum_q_h[:, 8] - cum_q_h[:, 0]) / (2.0 * Z90)) ** 2


def recalibrate(forecast: np.ndarray, realized: np.ndarray, origins: np.ndarray, known_at: np.ndarray,
                warmup: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Leak-free scale correction: c_k = mean(realized_j / forecast_j) over windows j whose
    outcome is known at origin k (known_at[j] <= origins[k]); c = 1 until `warmup` are known.
    mean(RV/F) is exactly the constant that minimises QLIKE.
    """
    forecast = np.asarray(forecast, dtype=float)
    ratio = np.asarray(realized, dtype=float) / np.maximum(forecast, 1e-300)
    scale = np.ones(len(forecast))
    total, known = 0.0, 0
    for k in range(len(forecast)):
        while known < k and known_at[known] <= origins[k]:
            total += ratio[known]
            known += 1
        if known >= warmup:
            scale[k] = total / known
    return forecast * scale, scale
