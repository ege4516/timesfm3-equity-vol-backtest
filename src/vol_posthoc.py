"""Post-hoc analyses of the volatility experiment. NOT pre-registered: descriptive only.

Adds log-HAR benchmarks (the usual strong benchmark under QLIKE) to the windows saved by the
pre-registered run and compares them with TimesFM on exactly the same windows, using the same
leak-free recalibration and the same pooled Newey-West test. The pre-registered outputs in
outputs/vol_experiment/ are read, never modified; results go to outputs/vol_experiment/posthoc/.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .data import build_features, load_raw, resolve_date_range
from .market_calendar import build_calendar
from .report import write_json
from .stats_tests import panel_dm
from .vol_experiment import CRITERIA, loss_matrix, prepare, win_share
from .vol_models import har_forecast, log_har_forecast

log = logging.getLogger(__name__)

LOG_HAR_MODELS = ("log_har", "log_har_long", "log_har_x_long", "log_har_xv_long")
COMPARE_MODELS = ("timesfm_full", "har_x_long", "har_xv_long") + LOG_HAR_MODELS
PAIRS = (
    ("timesfm_full", "log_har_x_long"),
    ("timesfm_full", "log_har_xv_long"),
    ("timesfm_full", "log_har_long"),
    ("timesfm_full", "log_har"),
    ("timesfm_full", "har_x_long"),
    ("log_har_x_long", "har_x_long"),
    ("log_har_xv_long", "har_xv_long"),
    ("log_har_xv_long", "log_har_x_long"),
)


def add_log_har(exp_dir: Path, years: int = 10, end: str = "2026-12-08", cache_dir: str = "data/cache",
                context_len: int = 256, horizon: int = 5, har_long: int = 1000) -> dict[str, pd.DataFrame]:
    """Recompute the daily GKYZ variance from cached data and add log-HAR forecasts per ticker.

    Alignment is asserted, not assumed: origin dates, realised variance and the stored
    HAR-X (1000d) forecasts must all be reproduced exactly from the recomputed inputs.
    """
    start, end_d = resolve_date_range(years, end)
    frames = {}
    for meta_path in sorted((exp_dir / "per_ticker").glob("*.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("status") != "ok" or not meta.get("earnings_ok"):
            continue
        ticker = meta["ticker"]
        frame = pd.read_csv(meta_path.with_suffix(".csv"), parse_dates=["origin", "target_end"])
        raw = load_raw(ticker, start, end_d, cache_dir)
        feats = build_features(raw, drop_spy=(ticker == "SPY"), rv_estimator="gkyz")
        cal_ext, earnings_ok = build_calendar(feats.index, ticker, horizon, cache_dir, prefer_cached_earnings=True)
        if not earnings_ok:
            log.warning("%s: cached earnings dates missing; skipped", ticker)
            continue
        origins = frame["origin_pos"].to_numpy()
        known = frame["known_at"].to_numpy()
        if not (feats.index[origins] == pd.DatetimeIndex(frame["origin"])).all():
            raise RuntimeError(f"{ticker}: recomputed data do not match the saved windows")
        var = feats["var_gk"].to_numpy(dtype=float)
        cs = np.concatenate([[0.0], np.cumsum(var)])
        if not np.allclose(cs[known + 1] - cs[origins + 1], frame["realized_var"], rtol=1e-9, atol=1e-15):
            raise RuntimeError(f"{ticker}: realised variance differs from the saved run")
        events = cal_ext.reindex(feats.index)["earnings"].to_numpy(dtype=float)
        if not np.allclose(har_forecast(var, origins, context_len, horizon, events=events, max_train=har_long),
                           frame["har_x_long"], rtol=1e-9):
            raise RuntimeError(f"{ticker}: event dummies differ from the saved run")
        vix = feats["vix"].to_numpy(dtype=float)
        frame["log_har"] = log_har_forecast(var, origins, context_len, horizon)
        frame["log_har_long"] = log_har_forecast(var, origins, context_len, horizon, max_train=har_long)
        frame["log_har_x_long"] = log_har_forecast(var, origins, context_len, horizon, events=events,
                                                   max_train=har_long)
        frame["log_har_xv_long"] = log_har_forecast(var, origins, context_len, horizon, events=events, vix=vix,
                                                    max_train=har_long)
        frames[ticker] = frame
    return frames


def compare(frames: dict[str, pd.DataFrame], warmup: int = 20) -> dict:
    prepared = {t: prepare(f, warmup, COMPARE_MODELS) for t, f in frames.items()}
    tickers = sorted(prepared)
    losses = {m: loss_matrix(prepared, m, tickers) for m in COMPARE_MODELS}

    models = {m: {"qlike_recal": float(losses[m].mean(axis=1).mean()),
                  "raw_bias_mean_F_over_mean_RV": float(sum(f.loc[f["eval"], m].sum() for f in prepared.values())
                                                        / sum(f.loc[f["eval"], "realized_var"].sum()
                                                              for f in prepared.values()))}
              for m in COMPARE_MODELS}
    best_log_har = min(LOG_HAR_MODELS, key=lambda m: models[m]["qlike_recal"])

    comparisons = {}
    for a, b in PAIRS + ((("timesfm_full", best_log_har),) if ("timesfm_full", best_log_har) not in PAIRS else ()):
        res = panel_dm(losses[a], losses[b])
        share, n, _ = win_share(losses[a], losses[b])
        comparisons[f"{a} vs {b}"] = {
            "ratio": res["ratio"], "p_one_sided": res["p_less"], "win_share": share, "tickers": n,
            "dates": res["dates"],
            "meets_prereg_thresholds": bool(res["ratio"] <= CRITERIA["max_ratio"] and res["p_less"] < CRITERIA["alpha"]
                                            and share >= CRITERIA["min_win_share"]),
        }

    by_year = {}
    la, lb = losses["timesfm_full"], losses[best_log_har]
    for year in sorted(set(la.index.year)):
        a, b = la[la.index.year == year], lb[lb.index.year == year]
        res = panel_dm(a, b, lags=2)
        share, _, _ = win_share(a, b)
        by_year[int(year)] = {"ratio": res["ratio"], "p_one_sided": res["p_less"], "win_share": share,
                              "dates": res["dates"]}
    return {"tickers": len(tickers), "best_log_har": best_log_har, "models": models,
            "comparisons": comparisons, "by_year_vs_best_log_har": by_year}


def terminal_summary(res: dict) -> str:
    lines = ["=" * 78, f"POST-HOC (not pre-registered): log-HAR benchmarks, {res['tickers']} tickers", "-" * 78,
             "Pooled recalibrated QLIKE per model (lower is better):"]
    for m, v in sorted(res["models"].items(), key=lambda kv: kv[1]["qlike_recal"]):
        lines.append(f"  {m:18s} {v['qlike_recal']:.4f}   raw bias {v['raw_bias_mean_F_over_mean_RV']:.3f}")
    lines += [f"best log-HAR: {res['best_log_har']}", "-" * 78,
              "Comparisons (ratio < 1 = first better; p one-sided; * = would meet the pre-registered thresholds)"]
    for name, c in res["comparisons"].items():
        star = "*" if c["meets_prereg_thresholds"] else " "
        lines.append(f" {star} {name:36s} ratio {c['ratio']:.4f}  p {c['p_one_sided']:.4f}  win {c['win_share']:.0%}")
    lines += ["-" * 78, f"By year: timesfm_full vs {res['best_log_har']}"]
    for year, r in res["by_year_vs_best_log_har"].items():
        lines.append(f"  {year}  ratio {r['ratio']:.3f}  p {r['p_one_sided']:.4f}  win {r['win_share']:.0%}")
    lines.append("=" * 78)
    return "\n".join(lines)


def run_posthoc(exp_dir: str | Path = "outputs/vol_experiment", **kwargs) -> dict:
    exp_dir = Path(exp_dir)
    frames = add_log_har(exp_dir, **kwargs)
    if not frames:
        raise RuntimeError("no usable per-ticker results found")
    res = compare(frames)
    out = exp_dir / "posthoc"
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(frames.values(), ignore_index=True).to_csv(out / "forecasts_with_log_har.csv", index=False)
    pd.DataFrame(res["comparisons"]).T.rename_axis("comparison").to_csv(out / "comparisons.csv")
    pd.DataFrame(res["models"]).T.rename_axis("model").to_csv(out / "models.csv")
    pd.DataFrame(res["by_year_vs_best_log_har"]).T.rename_axis("year").to_csv(out / "by_year.csv")
    write_json(out / "summary.json", {"note": "post-hoc, not pre-registered; descriptive only", **res})
    print(terminal_summary(res))
    return res
