"""Volatility experiment: estimator, benchmarks, leak-free calibration, pooled test, decision rule."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from conftest import make_raw
from src import market_calendar
from src import vol_experiment as vx
from src.config import QUANTILE_LEVELS
from src.data import build_features, gkyz_variance
from src.metrics import qlike
from src.model import MockForecaster
from src.stats_tests import hac_mean_test, panel_dm
from src.vol_models import (
    ewma_forecast,
    har_forecast,
    implied_variance,
    log_har_forecast,
    lognormal_mean_square,
    recalibrate,
)

L, H = 256, 5


# --------------------------------------------------------------------------- GKYZ


def test_gkyz_known_value():
    stock = pd.DataFrame({"Open": [100.0, 100.0], "High": [101.0, 110.0], "Low": [97.0, 95.0],
                          "Close": [98.0, 105.0], "Volume": [1.0, 1.0]}, index=pd.bdate_range("2024-01-01", periods=2))
    s2 = gkyz_variance(stock)
    expected = np.log(100 / 98) ** 2 + 0.5 * np.log(110 / 95) ** 2 - (2 * np.log(2) - 1) * np.log(105 / 100) ** 2
    assert np.isnan(s2.iloc[0])
    np.testing.assert_allclose(s2.iloc[1], expected)


def test_gkyz_non_negative_with_inconsistent_ohlc():
    stock = pd.DataFrame({"Open": [100.0, 101.0], "High": [100.5, 100.0], "Low": [99.0, 102.0],
                          "Close": [100.0, 103.0], "Volume": [1.0, 1.0]}, index=pd.bdate_range("2024-01-01", periods=2))
    assert gkyz_variance(stock).iloc[1] >= 0  # High below Close, Low above Open: widened first


def test_gkyz_features_prefix_invariant_and_rv_identity(raw):
    full = build_features(raw, rv_estimator="gkyz")
    for cut in (300, 700):
        t = full.index[cut]
        part = build_features({k: v.loc[:t] for k, v in raw.items()}, rv_estimator="gkyz")
        pd.testing.assert_frame_equal(part, full.loc[:t], check_exact=False, rtol=1e-12, atol=1e-14)
    rolling = full["var_gk"].rolling(5).sum()
    np.testing.assert_allclose(full["rv5"].iloc[4:] ** 2, rolling.iloc[4:], rtol=1e-10)


# --------------------------------------------------------------------------- benchmarks


def _var_series(n: int = 1200, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    log_v = np.zeros(n)
    for t in range(1, n):
        log_v[t] = 0.98 * log_v[t - 1] + rng.normal(0, 0.15)
    return 2e-4 * np.exp(log_v) * rng.chisquare(3, n) / 3


def test_constant_variance_gives_h_times_c():
    var = np.full(800, 3e-4)
    origins = np.array([300, 500, 790])
    events = np.zeros(800)
    events[::63] = 1.0
    vix = np.full(800, 18.0)
    for kwargs in ({}, {"events": events}, {"events": events, "vix": vix}, {"max_train": 1000}):
        np.testing.assert_allclose(har_forecast(var, origins, L, H, **kwargs), H * 3e-4, rtol=1e-8)
    np.testing.assert_allclose(ewma_forecast(var, origins, L, H), H * 3e-4, rtol=1e-12)


def test_har_does_not_look_past_the_origin():
    var = _var_series()
    rng = np.random.default_rng(1)
    events = (rng.random(len(var)) < 0.02).astype(float)
    vix = 15 + 5 * rng.random(len(var))
    o = 900
    base = har_forecast(var, np.array([o]), L, H, events=events, vix=vix)
    var2, vix2 = var.copy(), vix.copy()
    var2[o + 1:] *= 50.0
    vix2[o + 1:] = 80.0
    np.testing.assert_allclose(har_forecast(var2, np.array([o]), L, H, events=events, vix=vix2), base)
    long = har_forecast(var, np.array([o]), L, H, events=events, max_train=1000)
    np.testing.assert_allclose(har_forecast(var2, np.array([o]), L, H, events=events, max_train=1000), long)


def test_har_x_learns_the_event_jump():
    rng = np.random.default_rng(2)
    n = 1500
    events = np.zeros(n)
    events[40::63] = 1.0
    var = 1e-4 * rng.chisquare(4, n) / 4 + 2e-3 * events
    origins = np.arange(400, n - H - 1, 5)
    upcoming = np.array([events[o + 1: o + H + 1].any() for o in origins])
    realized = np.array([var[o + 1: o + H + 1].sum() for o in origins])
    plain = har_forecast(var, origins, L, H)
    with_x = har_forecast(var, origins, L, H, events=events)
    assert with_x[upcoming].mean() > plain[upcoming].mean()
    assert np.mean(qlike(realized, with_x)) < np.mean(qlike(realized, plain))


def test_har_xv_uses_vix():
    rng = np.random.default_rng(3)
    n = 1500
    log_vix = np.zeros(n)
    for t in range(1, n):
        log_vix[t] = 0.97 * log_vix[t - 1] + rng.normal(0, 0.08)
    vix = 18 * np.exp(log_vix)
    var = (vix / 100) ** 2 / 252 * np.exp(rng.normal(0, 0.6, n) - 0.18)
    origins = np.arange(400, n - H - 1, 5)
    realized = np.array([var[o + 1: o + H + 1].sum() for o in origins])
    events = np.zeros(n)
    plain = har_forecast(var, origins, L, H, events=events)
    with_v = har_forecast(var, origins, L, H, events=events, vix=vix)
    assert np.mean(qlike(realized, with_v)) < np.mean(qlike(realized, plain))


def test_log_har_constant_series_and_no_lookahead():
    var = np.full(800, 3e-4)
    origins = np.array([300, 500, 790])
    events = np.zeros(800)
    events[::63] = 1.0
    vix = np.full(800, 18.0)
    for kwargs in ({}, {"events": events}, {"events": events, "vix": vix}, {"max_train": 1000}):
        np.testing.assert_allclose(log_har_forecast(var, origins, L, H, **kwargs), H * 3e-4, rtol=1e-8)
    rand = _var_series()
    o = 900
    base = log_har_forecast(rand, np.array([o]), L, H, max_train=1000)
    rand2 = rand.copy()
    rand2[o + 1:] *= 50.0
    np.testing.assert_allclose(log_har_forecast(rand2, np.array([o]), L, H, max_train=1000), base)


def test_log_har_survives_zero_variance_days():
    var = _var_series()
    var[::7] = 0.0  # zero-range days with no overnight gap
    out = log_har_forecast(var, np.arange(300, 1100, 5), L, H, max_train=1000)
    assert np.isfinite(out).all() and (out > 0).all()


def test_lognormal_mean_square_is_exact_for_lognormal():
    mu, s = np.log(0.04), 0.3
    q = np.exp(mu + s * norm.ppf(QUANTILE_LEVELS))[None, :]
    np.testing.assert_allclose(lognormal_mean_square(q), np.exp(2 * mu + 2 * s**2), rtol=1e-10)


def test_implied_variance():
    sigma = 0.03
    cum = (sigma * norm.ppf(QUANTILE_LEVELS))[None, :]
    np.testing.assert_allclose(implied_variance(cum), sigma**2, rtol=1e-10)


def test_recalibration_is_leak_free_and_converges():
    w = 120
    origins = np.arange(w) * 5 + 300
    known = origins + 5
    forecast = np.ones(w)
    realized = np.full(w, 2.0)
    recal, scale = recalibrate(forecast, realized, origins, known, warmup=20)
    assert (scale[:20] == 1.0).all() and np.allclose(recal[21:], 2.0)
    realized2 = realized.copy()
    realized2[60:] = 100.0
    _, scale2 = recalibrate(forecast, realized2, origins, known, warmup=20)
    np.testing.assert_array_equal(scale[:61], scale2[:61])


# --------------------------------------------------------------------------- pooled test and decision


def _panel(values: np.ndarray, start: str = "2020-01-03") -> pd.DataFrame:
    idx = pd.bdate_range(start, periods=values.shape[0], freq="5B")
    return pd.DataFrame(values, index=idx, columns=[f"T{i}" for i in range(values.shape[1])])


def test_panel_dm_basics():
    rng = np.random.default_rng(0)
    base = rng.random((200, 8))
    same = panel_dm(_panel(base), _panel(base))
    assert same["stat"] == 0.0 and same["p_less"] == 0.5 and same["ratio"] == 1.0
    better = panel_dm(_panel(base), _panel(base + 0.1 + rng.normal(0, 0.02, base.shape)))
    assert better["p_less"] < 1e-6 and better["ratio"] < 1.0
    flipped = panel_dm(_panel(base + 0.1), _panel(base))
    assert flipped["p_less"] > 0.99


def test_panel_dm_ratio_uses_only_paired_cells():
    a = _panel(np.array([[1.0, np.nan], [1.0, 1.0], [1.0, 1.0]] * 5))
    b = _panel(np.array([[2.0, 4.0], [2.0, np.nan], [2.0, 2.0]] * 5))
    res = panel_dm(a, b)
    np.testing.assert_allclose(res["ratio"], 0.5)  # the unpaired 4.0 is ignored
    assert res["tickers_per_date"]["min"] == 1 and res["tickers_per_date"]["max"] == 2


def test_hac_lags_rule():
    assert hac_mean_test(np.random.default_rng(0).normal(size=450))["lags"] == 5


@pytest.mark.parametrize(
    "ratio,p,share,fail,bias,expected",
    [(0.97, 0.0499, 0.60, 0.10, 1.0, "DEVAM"),
     (0.9701, 0.01, 0.9, 0.0, 1.0, "DUR"),
     (0.90, 0.05, 0.9, 0.0, 1.0, "DUR"),
     (0.90, 0.01, 0.5999, 0.0, 1.0, "DUR"),
     (0.90, 0.01, 0.9, 0.11, 1.0, "GECERSIZ"),
     (0.90, 0.01, 0.9, 0.0, 0.49, "GECERSIZ"),
     (0.90, 0.01, 0.9, 0.0, 2.01, "GECERSIZ"),
     (0.90, 0.01, 0.9, 0.0, 1.20, "DEVAM")],
)
def test_decision_rule_boundaries(ratio, p, share, fail, bias, expected):
    out = vx.decide({"ratio": ratio, "p_less": p}, share,
                    {"earnings_fail_share": fail, "identity_ok": True, "benchmark_bias": bias})
    assert out["verdict"] == expected


# --------------------------------------------------------------------------- end to end


def _fake_earnings(failing: set[str]):
    def fake(ticker, cache_dir="data/cache", **kw):
        if ticker in failing:
            return None
        days = pd.bdate_range("2019-01-02", periods=1200)
        return days[30::63]
    return fake


def _run(tmp_path, monkeypatch, failing: set[str], name: str):
    seeds = {"AAA": 1, "BBB": 2, "CCC": 3, "DDD": 4}
    monkeypatch.setattr(vx, "load_raw", lambda t, *a, **k: make_raw(n=1100, seed=seeds[t]))
    monkeypatch.setattr(market_calendar, "earnings_reaction_days", _fake_earnings(failing))
    cfg = vx.VolExperimentConfig(tickers=list(seeds), min_windows=50, out_dir=str(tmp_path / name),
                                 cache_dir=str(tmp_path / "cache"), pause_s=0.0, n_mc=2000)
    return cfg, vx.run_experiment(cfg, MockForecaster(), sectors={"AAA": "Tech", "BBB": "Tech", "CCC": "Energy",
                                                                  "DDD": "Energy"})


def test_end_to_end_with_mock_and_resume(tmp_path, monkeypatch):
    cfg, s = _run(tmp_path, monkeypatch, failing=set(), name="clean")
    out = tmp_path / "clean"
    for f in ("summary.json", "comparisons.csv", "models.csv", "tickers.csv", "sectors.csv", "report.html",
              "ratio_by_ticker.png", "cumulative_loss_diff.png", "per_ticker/AAA.csv", "per_ticker/AAA.json"):
        assert (out / f).exists(), f
    assert s["decision"]["verdict"] in ("DEVAM", "DUR")
    assert s["counts"] == {"ok": 4, "primary": 4}
    assert s["validity_values"]["identity_ok"] is True
    assert vx.PRIMARY == ("timesfm_full", "har_xv_long")
    assert 0.8 < s["validity_values"]["benchmark_bias"] < 1.25  # units sanity on synthetic data (tighter than the rule)
    assert s["preregistration"]["sha256"] == vx.prereg_sha256()
    saved = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert saved["decision"]["verdict"] == s["decision"]["verdict"]

    # Resume: every ticker comes from per_ticker/, nothing is downloaded again.
    monkeypatch.setattr(vx, "load_raw", lambda *a, **k: (_ for _ in ()).throw(AssertionError("downloaded")))
    s2 = vx.run_experiment(cfg, MockForecaster(), sectors={})
    assert s2["primary"]["ratio"] == pytest.approx(s["primary"]["ratio"])


def test_posthoc_log_har_reproduces_saved_windows(tmp_path, monkeypatch):
    from src import vol_posthoc

    _run(tmp_path, monkeypatch, failing=set(), name="ph")
    seeds = {"AAA": 1, "BBB": 2, "CCC": 3, "DDD": 4}
    monkeypatch.setattr(vol_posthoc, "load_raw", lambda t, *a, **k: make_raw(n=1100, seed=seeds[t]))
    res = vol_posthoc.run_posthoc(tmp_path / "ph", cache_dir=str(tmp_path / "cache"))
    assert res["tickers"] == 4
    assert res["best_log_har"] in vol_posthoc.LOG_HAR_MODELS
    assert "timesfm_full vs log_har_x_long" in res["comparisons"]
    for f in ("comparisons.csv", "models.csv", "by_year.csv", "summary.json", "forecasts_with_log_har.csv"):
        assert (tmp_path / "ph" / "posthoc" / f).exists()
    # Inputs that do not match the saved run must be rejected, not silently compared.
    monkeypatch.setattr(vol_posthoc, "load_raw", lambda t, *a, **k: make_raw(n=1100, seed=seeds[t] + 10))
    with pytest.raises(RuntimeError):
        vol_posthoc.run_posthoc(tmp_path / "ph", cache_dir=str(tmp_path / "cache"))


def test_time_budget_stops_cleanly_and_resumes(tmp_path, monkeypatch):
    seeds = {"AAA": 1, "BBB": 2}
    monkeypatch.setattr(vx, "load_raw", lambda t, *a, **k: make_raw(n=1100, seed=seeds[t]))
    monkeypatch.setattr(market_calendar, "earnings_reaction_days", _fake_earnings(set()))
    base = dict(tickers=list(seeds), min_windows=50, out_dir=str(tmp_path / "tb"), cache_dir=str(tmp_path / "c"),
                pause_s=0.0, n_mc=2000)
    partial = vx.run_experiment(vx.VolExperimentConfig(**base, time_budget_s=0.0), MockForecaster())
    assert partial == {"status": "partial", "done": 0, "total": 2}  # budget already spent: stops before any work
    (tmp_path / "tb" / "per_ticker" / "BBB.json").write_text("{broken", encoding="utf-8")  # interrupted write
    full = vx.run_experiment(vx.VolExperimentConfig(**base), MockForecaster())
    assert full["counts"]["ok"] == 2


def test_earnings_failures_invalidate_instead_of_shrinking(tmp_path, monkeypatch):
    _, s = _run(tmp_path, monkeypatch, failing={"CCC"}, name="fail")
    assert s["counts"] == {"ok": 4, "primary": 3}
    assert s["decision"]["verdict"] == "GECERSIZ"  # 1/4 = 25% > 10%
    assert s["comparisons"]["timesfm_uni vs har"]["tickers"] == 4  # secondary set keeps CCC
    assert s["comparisons"]["PRIMARY timesfm_full vs har_xv_long"]["tickers"] == 3
    frame = pd.read_csv(tmp_path / "fail" / "per_ticker" / "CCC.csv")
    for col in ("timesfm_full", "har_xv", "har_xv_long"):
        assert frame[col].isna().all()  # no full_noearn and no event-less HAR-X in the primary pool
