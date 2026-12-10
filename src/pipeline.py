"""Per-ticker orchestration: data -> windows -> forecasts -> metrics -> strategies -> outputs."""

from __future__ import annotations

import logging
import math
import re
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import plotting
from .ablation import run_ablation
from .aggregation import METHODS, aggregate
from .backtest import BacktestResult, run_backtest, variant_spec, windows_frame
from .baselines import BASELINES, baseline_forecasts
from .calibration import conformalize
from .config import QUANTILE_LEVELS, RunConfig
from .data import build_features, load_raw, resolve_date_range
from .live import live_forecast
from .market_calendar import build_calendar
from .metrics import (
    coverage,
    directional_accuracy,
    mincer_zarnowitz,
    pinball,
    qlike,
    reliability,
    var_exceedance,
)
from .model import describe_device
from .report import terminal_summary, ticker_html, to_jsonable, write_json
from .stats_tests import binomial_greater, christoffersen, diebold_mariano, kupiec_pof, sharpe_bootstrap
from .strategy import expanding_threshold, fixed_threshold, run_strategy, signal_weights, vol_target_weights

log = logging.getLogger(__name__)

Z90 = 1.2815515655446004  # standard normal 90% quantile
SENSITIVITY_PCTS = (0.5, 0.7, 0.9, 1.0)


def safe_name(ticker: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", ticker).strip("_") or "TICKER"


# Files this pipeline writes. A new run removes its own previous versions so that, for
# example, an ablation chart from an earlier --ablation run does not linger next to a
# report that no longer mentions it. The forecast cache and any other files are kept.
ARTIFACTS = (
    "summary.json", "windows.csv", "config.json", "run_meta.json", "report.html", "live_forecast.json",
    "fan_chart_last_window.png", "fan_chart_live.png", "equity_curves.png", "calibration.png",
    "volatility.png", "ablation.png", "context_sweep.png", "ablation.csv", "context_sweep.csv",
)


def _clear_previous_outputs(out: Path) -> None:
    for name in ARTIFACTS:
        (out / name).unlink(missing_ok=True)


# --------------------------------------------------------------------------- forecast metrics


def evaluate_forecasts(result: BacktestResult, n_mc: int = 20000, seed: int = 42) -> dict:
    w = result.windows
    horizon = w.horizon
    y = result.realized_cum[:, -1]
    cq = result.cum_q[:, -1]
    steps = w.realized_ret
    momentum = w.contexts[:, 0, -horizon:].sum(axis=1)  # trailing H-day log return

    aggregation = {}
    for method in METHODS:
        q = result.cum_q if method == result.agg_method else aggregate(result.ret_q, method, n=n_mc, seed=seed)
        aggregation[method] = {
            "coverage": coverage(y, q[:, -1, 0], q[:, -1, 8]),
            "pinball": float(pinball(y, q[:, -1]).mean()),
            "var_exceedance": var_exceedance(y, q[:, -1, 0]),
            "mean_width": float(np.mean(q[:, -1, 8] - q[:, -1, 0])),
        }

    return {
        "directional_accuracy": directional_accuracy(result.median_cum, y),
        "momentum_accuracy": directional_accuracy(momentum, y)["accuracy"],
        "coverage_cum": coverage(y, cq[:, 0], cq[:, 8]),
        "coverage_cum_by_step": [coverage(result.realized_cum[:, h], result.cum_q[:, h, 0], result.cum_q[:, h, 8])
                                 for h in range(horizon)],
        "coverage_daily_by_step": [coverage(steps[:, h], result.ret_q[:, h, 0], result.ret_q[:, h, 8])
                                   for h in range(horizon)],
        "reliability_cum": reliability(y, cq),
        "reliability_daily": reliability(steps, result.ret_q),
        "pinball_cum": float(pinball(y, cq).mean()),
        "pinball_daily": float(pinball(steps, result.ret_q).mean()),
        "var_exceedance_cum": var_exceedance(y, cq[:, 0]),
        "var_exceedance_daily": var_exceedance(steps, result.ret_q[..., 0]),
        "mean_band_width_cum": float(np.mean(cq[:, 8] - cq[:, 0])),
        "aggregation": aggregation,
    }


def evaluate_baselines(result: BacktestResult) -> tuple[dict, dict]:
    """Same metrics for the classical baselines on identical windows. Returns (forecasts, table)."""
    w = result.windows
    y = result.realized_cum[:, -1]
    bl = baseline_forecasts(w.contexts, w.horizon)
    pl_tfm = pinball(y, result.cum_q[:, -1]).mean()
    table = {"timesfm": {
        "pinball_cum": float(pl_tfm),
        "pinball_daily": float(pinball(w.realized_ret, result.ret_q).mean()),
        "coverage_cum": coverage(y, result.cum_q[:, -1, 0], result.cum_q[:, -1, 8]),
        "var_exceedance_cum": var_exceedance(y, result.cum_q[:, -1, 0]),
        "mean_width_cum": float(np.mean(result.cum_q[:, -1, 8] - result.cum_q[:, -1, 0])),
    }}
    for name in BASELINES:
        q = bl[name]["cum_q"][:, -1]
        pl = pinball(y, q).mean()
        table[name] = {
            "pinball_cum": float(pl),
            "pinball_daily": float(pinball(w.realized_ret, bl[name]["ret_q"]).mean()),
            "coverage_cum": coverage(y, q[:, 0], q[:, 8]),
            "var_exceedance_cum": var_exceedance(y, q[:, 0]),
            "mean_width_cum": float(np.mean(q[:, 8] - q[:, 0])),
            "timesfm_pinball_skill": float(1.0 - pl_tfm / pl),
        }
    return bl, table


def evaluate_conformal(result: BacktestResult, ecfg) -> tuple[dict, dict]:
    w = result.windows
    cal = conformalize(result.realized_cum, result.cum_q[..., 0], result.cum_q[..., 8], w.origins,
                       w.target_end_positions, ecfg.conformal_alpha, ecfg.conformal_gamma,
                       ecfg.conformal_window, ecfg.conformal_warmup)
    act = cal["active"]
    y = result.realized_cum[act]
    raw_lo, raw_hi = result.cum_q[act, :, 0], result.cum_q[act, :, 8]
    lo, hi = cal["lo"][act], cal["hi"][act]
    exceed = y[:, -1] < lo[:, -1]
    summary = {
        "windows": int(act.sum()),
        "warmup": ecfg.conformal_warmup,
        "coverage_raw": coverage(y[:, -1], raw_lo[:, -1], raw_hi[:, -1]),
        "coverage_conformal": coverage(y[:, -1], lo[:, -1], hi[:, -1]),
        "var_raw": var_exceedance(y[:, -1], raw_lo[:, -1]),
        "var_conformal": float(exceed.mean()),
        "coverage_conformal_by_step": [coverage(y[:, h], lo[:, h], hi[:, h]) for h in range(w.horizon)],
        "mean_width_raw": float(np.mean(raw_hi[:, -1] - raw_lo[:, -1])),
        "mean_width_conformal": float(np.mean(hi[:, -1] - lo[:, -1])),
        "kupiec_conformal": kupiec_pof(exceed, ecfg.conformal_alpha),
        "final_alpha_lo": float(cal["alpha_lo"][-1, -1]),
        "final_alpha_hi": float(cal["alpha_hi"][-1, -1]),
    }
    return summary, cal


def evaluate_volatility(result: BacktestResult, bl: dict, overlap: int) -> tuple[dict, dict]:
    """h-day volatility forecasts vs the window's own realised RV (variance scale)."""
    w = result.windows
    realized = w.realized_rv[:, -1]
    rvar = realized**2
    sigmas = {
        "timesfm_rv": result.rv_q[:, -1].mean(axis=-1),  # RV channel: mean of the 9 quantiles
        "timesfm_implied": (result.cum_q[:, -1, 8] - result.cum_q[:, -1, 0]) / (2 * Z90),
        "ewma": bl["ewma"]["sigma_h"],
        "hist_vol": bl["rw_histvol"]["sigma_h"],
    }
    models, losses = {}, {}
    for name, s in sigmas.items():
        fvar = np.maximum(s, 1e-8) ** 2
        losses[name] = qlike(rvar, fvar)
        mz = mincer_zarnowitz(rvar, fvar)
        models[name] = {
            "qlike": float(losses[name].mean()),
            "mse_var": float(np.mean((rvar - fvar) ** 2)),
            "mz_a": mz["a"], "mz_b": mz["b"], "mz_r2": mz["r2"],
            "mean_forecast_vol": float(np.mean(s)),
        }
    out = {
        "realized_mean_vol": float(realized.mean()),
        "models": models,
        "dm_qlike_timesfm_rv_vs_ewma": diebold_mariano(losses["timesfm_rv"], losses["ewma"], overlap),
        "dm_qlike_timesfm_rv_vs_hist_vol": diebold_mariano(losses["timesfm_rv"], losses["hist_vol"], overlap),
    }
    return out, sigmas


# --------------------------------------------------------------------------- strategies


def signal_thresholds(width: np.ndarray, scfg, pct: float | None = None) -> np.ndarray:
    if scfg.band_rule == "fixed" and pct is None:
        if scfg.band_fixed is None:
            raise ValueError("--band-rule fixed needs --band-fixed")
        return fixed_threshold(len(width), scfg.band_fixed, scfg.min_history)
    return expanding_threshold(width, scfg.band_pct if pct is None else pct, scfg.min_history)


def run_schedules(features: pd.DataFrame, result: BacktestResult, scfg, schedules: dict[str, np.ndarray]) -> dict:
    """Run every weight schedule over the same post-warm-up window range."""
    w = result.windows
    start = scfg.min_history
    if w.n <= start + 1:
        raise ValueError(f"only {w.n} windows; need more than min_history={start} to evaluate strategies")
    origins = w.origins[start:]
    end_pos = int(w.target_end_positions[-1])
    realized = result.realized_cum[start:, -1]
    return {
        name: run_strategy(name, features, origins, weights[start:], end_pos, scfg.execution, scfg.cost_bps, realized)
        for name, weights in schedules.items()
    }


def threshold_sensitivity(features, result, scfg) -> dict:
    """Transparency table only: the main run's band_pct is fixed a priori, not chosen from this."""
    rows = {}
    for pct in SENSITIVITY_PCTS:
        thr = signal_thresholds(result.width_cum, scfg, pct=pct)
        weights = signal_weights(result.median_cum, result.width_cum, thr, scfg.min_edge)
        stats = run_schedules(features, result, scfg, {"signal": weights})["signal"].stats
        rows[f"pct_{pct:g}"] = {k: stats[k] for k in ("cagr", "sharpe", "max_drawdown", "exposure", "rebalances")}
    return rows


# --------------------------------------------------------------------------- run


def run_ticker(cfg: RunConfig, forecaster, raw: dict | None = None) -> dict:
    """Full single-ticker run. `raw` can be injected (tests use synthetic data)."""
    t_start = time.perf_counter()
    ticker = cfg.data.ticker.upper()
    out = Path(cfg.out_dir) / safe_name(ticker)
    out.mkdir(parents=True, exist_ok=True)
    _clear_previous_outputs(out)

    if raw is None:
        start, end = resolve_date_range(cfg.data.years, cfg.data.end)
        raw = load_raw(ticker, start, end, cfg.data.cache_dir, cfg.data.refresh)
    data_quality: dict = {}
    drop_spy = ticker == "SPY"
    if drop_spy:
        log.warning("target is SPY: the SPY covariate would duplicate the target, so it is dropped")
    features = build_features(raw, cfg.data.rv_window, drop_spy=drop_spy, report=data_quality,
                              rv_estimator=cfg.data.rv_estimator)

    fcfg, scfg, ecfg = cfg.forecast, cfg.strategy, cfg.evaluation

    # ---- calendar (past_future) covariates: data sessions + the next H sessions for the live window
    variant = fcfg.variant
    calendar_ext = calendar = None
    if variant_spec(variant)["use_pf"] or cfg.ablation:
        calendar_ext, earnings_ok = build_calendar(features.index, ticker, fcfg.horizon, cfg.data.cache_dir,
                                                   use_earnings=cfg.data.use_earnings)
        calendar = calendar_ext.reindex(features.index)
        data_quality["calendar_channels"] = list(calendar.columns)
        if not earnings_ok and variant_spec(variant)["use_pf"]:
            variant = variant.replace("_noearn", "") + "_noearn"
            log.warning("earnings channel unavailable: running variant '%s'", variant)

    result = run_backtest(features, forecaster, fcfg, variant=variant, calendar=calendar,
                          cache_dir=out / "cache", seed=ecfg.seed)
    w = result.windows
    overlap = max(1, math.ceil(w.horizon / w.step))
    if w.step < w.horizon:
        log.warning("step < horizon: windows overlap, so the Christoffersen and DM tests are approximate")

    forecast_metrics = evaluate_forecasts(result, fcfg.n_mc, ecfg.seed)
    bl, comparison = evaluate_baselines(result)
    volatility, sigmas = evaluate_volatility(result, bl, overlap)
    conformal_summary, cal = (evaluate_conformal(result, ecfg) if ecfg.conformal else (None, None))

    # ---- strategies (all on the same dates)
    thr = signal_thresholds(result.width_cum, scfg)
    w_signal = signal_weights(result.median_cum, result.width_cum, thr, scfg.min_edge)
    vt_rv = vol_target_weights(sigmas["timesfm_rv"], scfg.vol_target, w.horizon, scfg.max_leverage)
    vt_ewma = vol_target_weights(sigmas["ewma"], scfg.vol_target, w.horizon, scfg.max_leverage)
    schedules = {
        "signal": w_signal,
        "buy_hold": np.ones(w.n),
        "signal_vt": w_signal * vt_rv,
        "buy_hold_vt_timesfm": vt_rv,
        "buy_hold_vt_ewma": vt_ewma,
    }
    runs = run_schedules(features, result, scfg, schedules)
    strategies = {name: r.stats for name, r in runs.items()}

    # ---- significance tests
    y = result.realized_cum[:, -1]
    da = forecast_metrics["directional_accuracy"]
    exceed = y < result.cum_q[:, -1, 0]
    chris = christoffersen(exceed, 0.10)
    pl_tfm = pinball(y, result.cum_q[:, -1])
    tests = {
        "da_vs_random": binomial_greater(da["hits"], da["n"], 0.5),
        "da_vs_base_rate": binomial_greater(da["hits"], da["n"], da["base_rate_up"]),
        "kupiec": kupiec_pof(exceed, 0.10),
        "christoffersen_ind": chris["ind"],
        "christoffersen_cc": chris["cc"],
        "dm_pinball": {name: diebold_mariano(pl_tfm, pinball(y, bl[name]["cum_q"][:, -1]), overlap)
                       for name in BASELINES},
        "sharpe_diff_signal_vs_buy_hold": sharpe_bootstrap(
            runs["signal"].daily["net_ret"].to_numpy(), runs["buy_hold"].daily["net_ret"].to_numpy(),
            ecfg.bootstrap_reps, ecfg.bootstrap_block, ecfg.seed),
        "sharpe_diff_bh_vt_timesfm_vs_bh_vt_ewma": sharpe_bootstrap(
            runs["buy_hold_vt_timesfm"].daily["net_ret"].to_numpy(),
            runs["buy_hold_vt_ewma"].daily["net_ret"].to_numpy(),
            ecfg.bootstrap_reps, ecfg.bootstrap_block, ecfg.seed),
    }
    sensitivity = threshold_sensitivity(features, result, scfg)

    # ---- per-window table
    frame = windows_frame(result)
    frame["threshold"] = thr
    for name, weights in schedules.items():
        frame[f"w_{name}"] = weights
    frame["active_strategy"] = np.arange(w.n) >= scfg.min_history
    for name, s in sigmas.items():
        frame[f"sigma{w.horizon}_{name}"] = s
    for name in BASELINES:
        frame[f"{name}_cum_p10"] = bl[name]["cum_q"][:, -1, 0]
        frame[f"{name}_cum_p90"] = bl[name]["cum_q"][:, -1, 8]
    if cal is not None:
        frame["conformal_cum_p10"] = cal["lo"][:, -1]
        frame["conformal_cum_p90"] = cal["hi"][:, -1]
        frame["conformal_active"] = cal["active"]
    frame.to_csv(out / "windows.csv", index=False)

    # ---- plots
    plots = make_plots(out, ticker, features, result, forecast_metrics, bl, cal, runs, strategies, sigmas, scfg)

    live = None
    if cfg.live:
        live = live_forecast(features, forecaster, cfg, variant, calendar_ext, result, out, ticker)
        plots["fan_chart_live"] = out / "fan_chart_live.png"
    ablation = None
    if cfg.ablation:
        ablation = run_ablation(features, forecaster, cfg, calendar, out, variant, run_schedules)
        plots["ablation"] = out / "ablation.png"
        plots["context_sweep"] = out / "context_sweep.png"

    summary = {
        "ticker": ticker,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "variant": result.variant,
        "n_windows": w.n,
        "horizon": w.horizon,
        "context_len": w.context_len,
        "step": w.step,
        "execution": scfg.execution,
        "cost_bps": scfg.cost_bps,
        "period": {
            "first_origin": str(w.origin_dates[0].date()),
            "last_origin": str(w.origin_dates[-1].date()),
            "last_target": str(w.dates[w.target_end_positions[-1]].date()),
        },
        "model": describe_device(forecaster),
        "data_quality": data_quality,
        "forecast": forecast_metrics,
        "forecast_comparison": comparison,
        "conformal": conformal_summary,
        "volatility": volatility,
        "strategies": strategies,
        "threshold_sensitivity": sensitivity,
        "tests": tests,
        "live": live,
        "ablation": ablation,
        "plots": {k: str(v) for k, v in plots.items()},
        "out_dir": str(out),
    }
    if cfg.html:
        summary["report"] = str(ticker_html(to_jsonable(summary), out))
    write_json(out / "summary.json", summary)
    cfg.save(out / "config.json")
    write_json(out / "run_meta.json", {
        "model": summary["model"],
        "inference_seconds": result.seconds,
        "total_seconds": time.perf_counter() - t_start,
        "data_range": {"start": data_quality.get("start"), "end": data_quality.get("end")},
        "packages": _package_versions(),
    })
    print(terminal_summary(summary))
    return summary


def make_plots(out, ticker, features, result, fm, bl, cal, runs, strategies, sigmas, scfg) -> dict:
    w = result.windows
    plots = {}
    k = w.n - 1
    origin_pos = int(w.origins[k])
    conformal_prices = None
    if cal is not None:
        conformal_prices = np.stack([w.p0[k] * np.exp(cal["lo"][k]), w.p0[k] * np.exp(cal["hi"][k])], axis=1)
    plots["fan_chart_last_window"] = plotting.fan_chart(
        features["close"].iloc[max(0, origin_pos - 59): origin_pos + 1], w.origin_dates[k], float(w.p0[k]),
        pd.DatetimeIndex(w.target_dates[k]), result.price_q[k], out / "fan_chart_last_window.png",
        title=f"{ticker}: last evaluated window (origin {w.origin_dates[k].date()})",
        subtitle=f"TimesFM 3.0 [{result.variant}] {w.horizon}-day price fan, deciles via {result.agg_method} "
                 "aggregation; adjusted prices",
        realized=w.p0[k] * np.exp(result.realized_cum[k]),
        conformal=conformal_prices,
    )
    plots["equity_curves"] = plotting.equity_curves(
        {n: r.daily for n, r in runs.items()}, strategies, out / "equity_curves.png",
        title=f"{ticker}: strategies vs buy & hold ({scfg.execution}, {scfg.cost_bps:g} bps/side)")

    y = result.realized_cum[:, -1]
    curves = {"timesfm": fm["reliability_cum"]}
    for name in BASELINES:
        curves[name] = reliability(y, bl[name]["cum_q"][:, -1])
    by_step = {"timesfm daily step": np.array(fm["coverage_daily_by_step"]),
               "timesfm cumulative": np.array(fm["coverage_cum_by_step"])}
    inside = ((y >= result.cum_q[:, -1, 0]) & (y <= result.cum_q[:, -1, 8])).astype(float)
    rolling = {"timesfm": pd.Series(inside, index=w.origin_dates).rolling(20).mean().dropna()}
    if cal is not None:
        act = cal["active"]
        yc = result.realized_cum[act]
        by_step["conformal cumulative"] = np.array(
            [coverage(yc[:, h], cal["lo"][act, h], cal["hi"][act, h]) for h in range(w.horizon)])
        inside_c = ((y >= cal["lo"][:, -1]) & (y <= cal["hi"][:, -1])).astype(float)
        rolling["timesfm_conformal"] = pd.Series(inside_c[act], index=w.origin_dates[act]).rolling(20).mean().dropna()
    plots["calibration"] = plotting.calibration_plot(
        QUANTILE_LEVELS, curves, w.n, by_step, rolling, out / "calibration.png",
        title=f"{ticker}: quantile calibration, TimesFM 3.0 [{result.variant}] vs baselines")

    ann = np.sqrt(252 / w.horizon)
    plots["volatility"] = plotting.volatility_plot(
        w.dates[w.target_end_positions], w.realized_rv[:, -1] * ann,
        {"timesfm": sigmas["timesfm_rv"] * ann, "ewma": sigmas["ewma"] * ann},
        out / "volatility.png", title=f"{ticker}: {w.horizon}-day volatility forecast (TimesFM RV channel vs EWMA)")
    return plots


def _package_versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version

    versions = {}
    for pkg in ("timesfm", "torch", "yfinance", "pandas", "numpy", "scipy", "matplotlib"):
        try:
            versions[pkg] = version(pkg)
        except PackageNotFoundError:
            versions[pkg] = None
    return versions
