"""Forward-looking forecast from the latest close (no realised values to score against)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import plotting
from .aggregation import aggregate
from .backtest import BacktestResult, make_live_window, variant_spec
from .calibration import aci_offsets
from .market_calendar import trading_days_after
from .report import write_json
from .strategy import vol_target_weights


def _live_conformal(result: BacktestResult, live_origin: int, ecfg) -> tuple[np.ndarray, np.ndarray]:
    """Offsets for a pseudo-window at the live origin; every backtest outcome is known by then."""
    w = result.windows
    origins = np.append(w.origins, live_origin)
    known_at = np.append(w.target_end_positions, np.iinfo(np.int64).max)
    d_lo, d_hi = np.zeros(w.horizon), np.zeros(w.horizon)
    for h in range(w.horizon):
        s_lo = np.append(result.cum_q[:, h, 0] - result.realized_cum[:, h], 0.0)
        s_hi = np.append(result.realized_cum[:, h] - result.cum_q[:, h, 8], 0.0)
        args = (ecfg.conformal_alpha, ecfg.conformal_gamma, ecfg.conformal_window, ecfg.conformal_warmup)
        d_lo[h] = aci_offsets(s_lo, origins, known_at, *args)[0][-1]
        d_hi[h] = aci_offsets(s_hi, origins, known_at, *args)[0][-1]
    return d_lo, d_hi


def live_forecast(features: pd.DataFrame, forecaster, cfg, variant: str, calendar_ext: pd.DataFrame | None,
                  result: BacktestResult, out: Path, ticker: str) -> dict:
    fcfg, scfg, ecfg = cfg.forecast, cfg.strategy, cfg.evaluation
    spec = variant_spec(variant)
    n, L, H = len(features), fcfg.context_len, fcfg.horizon

    future_cal = None
    if spec["use_pf"]:
        if calendar_ext is None or calendar_ext.index[n - 1] != features.index[-1]:
            raise ValueError("live forecast needs calendar covariates aligned with the data")
        future_cal = calendar_ext.iloc[n - L : n + H]
        dates = calendar_ext.index[n : n + H]
    else:
        dates = trading_days_after(features.index[-1], H)
    window = make_live_window(features, L, H, future_cal)

    out_f = forecaster.predict(
        [window["context"]], H,
        past_only_covariates=[window["past_only"]] if spec["use_po"] else None,
        past_future_covariates=[window["past_future"]] if spec["use_pf"] else None,
        univariate=spec["univariate"], symmetric=spec["symmetric"],
    )[0]
    ret_q, rv_q = out_f.quantiles[0], out_f.quantiles[1]
    cum_q = aggregate(ret_q[None], fcfg.agg_method, n=fcfg.n_mc, seed=ecfg.seed)[0]
    p0 = window["p0"]
    price_q = p0 * np.exp(cum_q)

    median, width = cum_q[-1, 4], cum_q[-1, 8] - cum_q[-1, 0]
    past_widths = result.width_cum  # every backtest window is in the past at this point
    if scfg.band_rule == "fixed" and scfg.band_fixed is not None:
        thr = scfg.band_fixed
    else:
        thr = np.inf if scfg.band_pct >= 1.0 else float(np.quantile(past_widths, scfg.band_pct))
    long = bool(median > scfg.min_edge and width < thr)
    sigma = float(rv_q[-1].mean())
    vt = float(vol_target_weights(np.array([sigma]), scfg.vol_target, H, scfg.max_leverage)[0])

    conformal = None
    if ecfg.conformal and result.windows.n > ecfg.conformal_warmup:
        d_lo, d_hi = _live_conformal(result, n - 1, ecfg)
        conformal = np.stack([p0 * np.exp(cum_q[:, 0] - d_lo), p0 * np.exp(cum_q[:, 8] + d_hi)], axis=1)

    plotting.fan_chart(
        features["close"].iloc[-60:], features.index[-1], p0, pd.DatetimeIndex(dates), price_q,
        out / "fan_chart_live.png",
        title=f"{ticker}: live {H}-day forecast from the close of {features.index[-1].date()}",
        subtitle=f"TimesFM 3.0 [{variant}] price fan (deciles); forecast only, not investment advice",
        conformal=conformal,
    )
    live = {
        "origin": str(features.index[-1].date()),
        "close": p0,
        "dates": [str(d.date()) for d in dates],
        "price_p10": price_q[:, 0],
        "price_p50": price_q[:, 4],
        "price_p90": price_q[:, 8],
        "cum_return_quantiles_h": cum_q[-1],
        "expected_vol_annualised": sigma * np.sqrt(252 / H),
        "signal": "LONG" if long else "FLAT",
        "signal_rule": {"median_cum": median, "band_width": width, "threshold": thr, "min_edge": scfg.min_edge},
        "vol_target_weight": vt,
        "conformal_p10": None if conformal is None else conformal[:, 0],
        "conformal_p90": None if conformal is None else conformal[:, 1],
        "variant": variant,
        "note": "Forecast only. Not investment advice. TimesFM 3.0 weights: non-commercial license.",
    }
    write_json(out / "live_forecast.json", live)
    return live
