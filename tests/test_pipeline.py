"""Leakage, tensor-shape and end-to-end checks (all offline, mock model)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from conftest import SpyForecaster, make_raw, perturb_after
from src.backtest import make_windows, run_backtest
from src.config import DataConfig, ForecastConfig, RunConfig, StrategyConfig
from src.data import build_features
from src.model import MockForecaster
from src.pipeline import run_ticker
from src.strategy import expanding_threshold

L, H = 128, 5


def _fcfg(**kw) -> ForecastConfig:
    base = dict(context_len=L, horizon=H, step=5, use_cache=False, variant="joint_po", n_mc=2000)
    base.update(kw)
    return ForecastConfig(**base)


def _calendar(index: pd.DatetimeIndex) -> pd.DataFrame:
    t = np.arange(len(index))
    return pd.DataFrame(
        {"dow": index.day_of_week / 4.0, "month_end": (t % 21 == 20).astype(float),
         "opex": (t % 21 == 14).astype(float), "fomc": (t % 32 == 7).astype(float),
         "earnings": (t % 63 == 30).astype(float)},
        index=index,
    )


# --------------------------------------------------------------------------- leakage


def test_feature_prefix_invariance(raw):
    """Features computed on data truncated at t equal the full-sample features up to t."""
    full = build_features(raw)
    for cut in (150, 400, 777):
        t = full.index[cut]
        part = build_features({k: v.loc[:t] for k, v in raw.items()})
        pd.testing.assert_frame_equal(part, full.loc[:t], check_exact=False, rtol=1e-12, atol=1e-12)


def test_spy_forecaster_sees_no_future(raw):
    """Scrambling everything after an origin must not change any input sent for earlier origins."""
    cfg = _fcfg(variant="full")
    feats1 = build_features(raw)
    spy1 = SpyForecaster()
    res1 = run_backtest(feats1, spy1, cfg, calendar=_calendar(feats1.index))

    k_cut = res1.windows.n // 2
    cut = res1.windows.origin_dates[k_cut]
    perturbed = perturb_after(raw, cut)
    feats2 = build_features(perturbed)
    spy2 = SpyForecaster()
    res2 = run_backtest(feats2, spy2, cfg, calendar=_calendar(feats2.index))

    assert np.array_equal(res1.windows.origins, res2.windows.origins)
    c1, c2 = spy1.calls[0], spy2.calls[0]
    for k in range(k_cut + 1):
        assert np.array_equal(c1["contexts"][k], c2["contexts"][k]), f"context {k} changed"
        assert np.array_equal(c1["past_only"][k], c2["past_only"][k]), f"past-only covariates {k} changed"
        # Calendar covariates may cover the horizon (known in advance) and do not depend on prices.
        assert np.array_equal(c1["past_future"][k], c2["past_future"][k])
    later = [not np.array_equal(c1["contexts"][k], c2["contexts"][k]) for k in range(k_cut + 1, res1.windows.n)]
    assert any(later), "perturbation had no effect; the test would be vacuous"
    np.testing.assert_array_equal(res1.ret_q[: k_cut + 1], res2.ret_q[: k_cut + 1])
    np.testing.assert_array_equal(res1.rv_q[: k_cut + 1], res2.rv_q[: k_cut + 1])


def test_window_dates_strictly_ordered(raw):
    feats = build_features(raw)
    w = make_windows(feats, L, H, 5)
    ret = feats["ret"].to_numpy(np.float32)
    for k, o in enumerate(w.origins):
        context_dates = feats.index[o - L + 1 : o + 1]
        targets = pd.DatetimeIndex(w.target_dates[k])
        assert context_dates[-1] == w.origin_dates[k] < targets[0]
        assert list(targets) == list(feats.index[o + 1 : o + H + 1])  # contiguous trading days
        np.testing.assert_array_equal(w.contexts[k, 0], ret[o - L + 1 : o + 1])
    assert w.origins[-1] == len(feats) - 1 - H  # most recent complete window included
    assert (np.diff(w.origins) == 5).all()


def test_threshold_uses_only_past_windows():
    rng = np.random.default_rng(0)
    widths = rng.random(100)
    thr1 = expanding_threshold(widths, 0.7, 20)
    widths2 = widths.copy()
    widths2[60:] = 99.0
    thr2 = expanding_threshold(widths2, 0.7, 20)
    np.testing.assert_array_equal(thr1[:61], thr2[:61])
    assert np.isnan(thr1[:20]).all()


def test_unadjusted_split_volume_is_rescaled(raw):
    raw = dict(raw)
    stock = raw["stock"].copy()
    stock["Volume"] = (stock["Volume"] / 10).round().astype("int64")  # integer volumes, as in the CSV cache
    stock["Stock Splits"] = 0.0
    day = stock.index[400]
    stock.loc[day, "Stock Splits"] = 4.0
    stock.loc[stock.index >= day, "Volume"] *= 4  # Yahoo left pre-split volume unadjusted
    raw["stock"] = stock
    report: dict = {}
    feats = build_features(raw, report=report)
    assert report["splits"][0]["volume_rescaled"] is True
    assert abs(feats.loc[day, "vol_chg"]) < 1.0  # the artificial log(4) jump is gone


def test_ffill_only_no_backfill(raw):
    raw = dict(raw)
    raw["vix"] = raw["vix"].iloc[30:]  # VIX starts later than the stock
    feats = build_features(raw)
    assert feats.index[0] > raw["vix"].index[0]  # leading rows dropped, never backfilled
    gaps = feats.index.difference(raw["tnx"].index)
    assert len(gaps) > 0
    assert (feats.loc[gaps, "tnx_chg"] == 0.0).all()  # bond holiday -> carried level -> zero change
    assert not feats.isna().any().any()


# --------------------------------------------------------------------------- shapes


def test_tensor_shapes(raw):
    feats = build_features(raw)
    w = make_windows(feats, L, H, 5, calendar=_calendar(feats.index))
    assert w.contexts.shape == (w.n, 2, L)
    assert w.past_only.shape == (w.n, 4, L)
    assert w.past_future.shape == (w.n, 5, L + H)
    assert w.contexts.dtype == np.float32

    model = MockForecaster()
    for kwargs in ({}, {"univariate": True}):
        outs = model.predict(list(w.contexts[:8]), H, past_only_covariates=list(w.past_only[:8]),
                             past_future_covariates=list(w.past_future[:8]), **kwargs)
        for o in outs:
            assert o.forecast.shape == (2, H)
            assert o.quantiles.shape == (2, H, 9)
            assert (np.diff(o.quantiles, axis=-1) >= 0).all()
            np.testing.assert_array_equal(o.quantiles[..., 4], o.forecast)
            assert (o.quantiles[1] >= 0).all()  # RV row is non-negative


def test_covariate_length_mismatch_is_rejected(raw):
    feats = build_features(raw)
    w = make_windows(feats, L, H, 5)
    with pytest.raises(ValueError):
        MockForecaster().predict(list(w.contexts[:2]), H, past_only_covariates=[c[:, :-1] for c in w.past_only[:2]])


# --------------------------------------------------------------------------- end to end


def test_mock_backtest_end_to_end(tmp_path):
    cfg = RunConfig(
        data=DataConfig(ticker="TEST", use_earnings=False),
        forecast=_fcfg(),
        strategy=StrategyConfig(min_history=10),
        out_dir=str(tmp_path),
        live=False,
        html=False,
    )
    summary = run_ticker(cfg, MockForecaster(), raw=make_raw())
    out = tmp_path / "TEST"
    for name in ("summary.json", "windows.csv", "config.json", "run_meta.json",
                 "fan_chart_last_window.png", "equity_curves.png", "calibration.png"):
        assert (out / name).exists(), name
    saved = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert saved["n_windows"] == summary["n_windows"] > 50
    fc = summary["forecast"]
    for key in ("coverage_cum", "pinball_cum", "var_exceedance_cum"):
        assert np.isfinite(fc[key])
    assert 0 <= fc["directional_accuracy"]["accuracy"] <= 1
    assert set(summary["strategies"]) >= {"signal", "buy_hold"}
    bh, sig = summary["strategies"]["buy_hold"], summary["strategies"]["signal"]
    assert bh["start"] == sig["start"] and bh["end"] == sig["end"]  # same evaluation window
    assert bh["exposure"] == 1.0


def test_mock_full_outputs_live_ablation_html(tmp_path):
    """Calendar variant (no earnings: offline), live forecast, ablation and the HTML report."""
    cfg = RunConfig(
        data=DataConfig(ticker="TEST", use_earnings=False),
        forecast=_fcfg(variant="full"),
        strategy=StrategyConfig(min_history=10),
        out_dir=str(tmp_path),
        live=True,
        html=True,
        ablation=True,
        context_sweep=(64, 128),
    )
    summary = run_ticker(cfg, MockForecaster(), raw=make_raw())
    out = tmp_path / "TEST"
    assert summary["variant"] == "full_noearn"  # earnings channel dropped -> distinct name
    for name in ("fan_chart_live.png", "live_forecast.json", "ablation.csv", "context_sweep.csv",
                 "ablation.png", "context_sweep.png", "report.html"):
        assert (out / name).exists(), name
    live = summary["live"]
    assert len(live["dates"]) == H and live["signal"] in ("LONG", "FLAT")
    assert pd.Timestamp(live["dates"][0]) > pd.Timestamp(live["origin"])
    assert live["price_p10"][-1] <= live["price_p50"][-1] <= live["price_p90"][-1]
    variants = summary["ablation"]["variants"]
    assert {"uni", "joint", "joint_po", "full_noearn", "full_sym_noearn", "ewma"} <= set(variants)
    assert len({row["windows"] for row in variants.values()}) == 1  # common origins
    html_text = (out / "report.html").read_text(encoding="utf-8")
    assert "yatırım tavsiyesi değildir" in html_text and "data:image/png;base64" in html_text


def test_universe_mode(tmp_path, monkeypatch):
    from src import pipeline
    from src.universe import run_universe

    seeds = {"AAA": 1, "BBB": 2}
    monkeypatch.setattr(pipeline, "load_raw", lambda ticker, *a, **k: make_raw(seed=seeds[ticker]))
    cfg = RunConfig(data=DataConfig(use_earnings=False), forecast=_fcfg(), strategy=StrategyConfig(min_history=10),
                    out_dir=str(tmp_path), live=False, html=True)
    summaries = run_universe(cfg, ["AAA", "BBB"], MockForecaster())
    assert set(summaries) == {"AAA", "BBB"}
    table = pd.read_csv(tmp_path / "universe" / "universe_summary.csv", index_col=0)
    assert list(table.index) == ["AAA", "BBB"] and "p_da_holm" in table
    assert (tmp_path / "universe" / "report.html").exists()
