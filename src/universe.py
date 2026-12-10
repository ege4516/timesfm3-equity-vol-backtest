"""Multi-ticker runs: one model load, per-ticker outputs, and a combined summary."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from . import plotting
from .config import RunConfig
from .data import DataError
from .pipeline import run_ticker
from .report import universe_html, write_json
from .stats_tests import holm

log = logging.getLogger(__name__)


def _row(s: dict) -> dict:
    fc, st, tests = s["forecast"], s["strategies"], s["tests"]
    da = fc["directional_accuracy"]
    vol = s["volatility"]["models"]
    return {
        "windows": s["n_windows"],
        "variant": s["variant"],
        "da": da["accuracy"],
        "da_hits": da["hits"],
        "da_n": da["n"],
        "base_rate_up": da["base_rate_up"],
        "p_da_gt_50": tests["da_vs_random"]["p_value"],
        "coverage": fc["coverage_cum"],
        "var_exceedance": fc["var_exceedance_cum"],
        "pinball_skill_vs_ewma": s["forecast_comparison"]["ewma"]["timesfm_pinball_skill"],
        "qlike_timesfm_rv": vol["timesfm_rv"]["qlike"],
        "qlike_ewma": vol["ewma"]["qlike"],
        "sharpe_signal": st["signal"]["sharpe"],
        "sharpe_buy_hold": st["buy_hold"]["sharpe"],
        "sharpe_bh_vt_timesfm": st["buy_hold_vt_timesfm"]["sharpe"],
        "mdd_signal": st["signal"]["max_drawdown"],
        "mdd_buy_hold": st["buy_hold"]["max_drawdown"],
    }


def write_universe(summaries: dict[str, dict], failures: dict[str, str], cfg: RunConfig) -> Path:
    out = Path(cfg.out_dir) / "universe"
    out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame({t: _row(s) for t, s in summaries.items()}).T
    table.index.name = "ticker"
    adjusted = holm(table["p_da_gt_50"].astype(float).to_dict())
    table["p_da_holm"] = pd.Series(adjusted)
    hits, n = int(table["da_hits"].sum()), int(table["da_n"].sum())
    pooled = hits / n if n else float("nan")
    table.to_csv(out / "universe_summary.csv")

    numeric = table.drop(columns=["variant"]).astype(float)
    plot = plotting.metric_bars(
        numeric,
        [("da", "Directional accuracy", 0.5, "{:.1%}"), ("coverage", "p10-p90 coverage", 0.8, "{:.1%}"),
         ("pinball_skill_vs_ewma", "Pinball skill vs EWMA", None, "{:+.1%}"),
         ("sharpe_signal", "Sharpe: signal", None, "{:.2f}"),
         ("sharpe_buy_hold", "Sharpe: buy & hold", None, "{:.2f}")],
        out / "universe.png", title=f"TimesFM 3.0 across {len(table)} tickers",
    )
    notes = (f"Havuzlanmış yön doğruluğu {pooled:.1%} ({hits}/{n}); hisseler birbiriyle korelasyonlu olduğu için "
             "yalnızca betimleyicidir. Hisse bazlı p-değerleri Holm yöntemiyle düzeltildi (p_da_holm).")
    if failures:
        notes += " İşlenemeyen hisseler: " + ", ".join(f"{t} ({e})" for t, e in failures.items())
    write_json(out / "universe_summary.json", {"tickers": table.to_dict(orient="index"), "pooled_da": pooled,
                                               "pooled_hits": hits, "pooled_n": n, "failures": failures})
    if cfg.html:
        universe_html(table, plot, out, notes)

    cols = ["da", "base_rate_up", "p_da_holm", "coverage", "var_exceedance", "pinball_skill_vs_ewma",
            "sharpe_signal", "sharpe_buy_hold"]
    print("\nUniverse summary (pooled DA is descriptive only; p-values Holm-adjusted)")
    print(numeric.reindex(columns=[c for c in cols if c in numeric]).assign(
        p_da_holm=table["p_da_holm"].astype(float)).round(3).to_string())
    print(f"Pooled directional accuracy: {pooled:.3f} ({hits}/{n})  ->  {out}")
    return out


def run_universe(cfg: RunConfig, tickers: list[str], forecaster) -> dict:
    summaries, failures = {}, {}
    for ticker in tickers:
        log.info("=== %s ===", ticker)
        try:
            summaries[ticker] = run_ticker(cfg.with_ticker(ticker), forecaster)
        except (DataError, ValueError) as exc:
            if len(tickers) == 1:
                raise
            log.error("%s failed: %s", ticker, exc)
            failures[ticker] = str(exc)
    if not summaries:
        raise DataError(f"no ticker could be processed: {failures}")
    if len(tickers) > 1:
        write_universe(summaries, failures, cfg)
    return summaries
