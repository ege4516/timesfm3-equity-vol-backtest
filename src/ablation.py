"""Which inputs help? Variants and context lengths on one common set of forecast origins."""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from . import plotting
from .backtest import VARIANT_SPEC, BacktestResult, run_backtest
from .baselines import BASELINES, baseline_forecasts
from .metrics import coverage, directional_accuracy, pinball, qlike, var_exceedance
from .stats_tests import diebold_mariano
from .strategy import expanding_threshold, signal_weights

log = logging.getLogger(__name__)

ABLATION_VARIANTS = ("uni", "joint", "joint_po", "full", "full_sym")
REFERENCE = "joint_po"  # the configuration in the original prompt


def _row(res: BacktestResult, features: pd.DataFrame, scfg, run_schedules) -> dict:
    w = res.windows
    y = res.realized_cum[:, -1]
    thr = expanding_threshold(res.width_cum, scfg.band_pct, scfg.min_history)
    weights = signal_weights(res.median_cum, res.width_cum, thr, scfg.min_edge)
    sharpe = run_schedules(features, res, scfg, {"signal": weights})["signal"].stats["sharpe"]
    rv_sigma = res.rv_q[:, -1].mean(axis=-1)
    return {
        "windows": w.n,
        "directional_accuracy": directional_accuracy(res.median_cum, y)["accuracy"],
        "coverage_cum": coverage(y, res.cum_q[:, -1, 0], res.cum_q[:, -1, 8]),
        "pinball_cum": float(pinball(y, res.cum_q[:, -1]).mean()),
        "var_exceedance_cum": var_exceedance(y, res.cum_q[:, -1, 0]),
        "qlike_rv": float(qlike(w.realized_rv[:, -1] ** 2, np.maximum(rv_sigma, 1e-8) ** 2).mean()),
        "signal_sharpe": sharpe,
        "seconds": res.seconds,
    }


def run_ablation(features, forecaster, cfg, calendar: pd.DataFrame | None, out: Path, main_variant: str,
                 run_schedules) -> dict:
    fcfg, scfg = cfg.forecast, cfg.strategy
    sweep = sorted(set(cfg.context_sweep) | {fcfg.context_len})
    min_origin = max(sweep) - 1  # same origins for every row, so rows are comparable
    has_cal = calendar is not None
    suffix = "" if (not has_cal or "earnings" in calendar.columns) else "_noearn"

    def label(v: str) -> str:
        return v + suffix if VARIANT_SPEC[v]["use_pf"] else v

    variants = [v for v in ABLATION_VARIANTS if has_cal or not VARIANT_SPEC[v]["use_pf"]]
    results: dict[str, BacktestResult] = {}
    rows: dict[str, dict] = {}
    for v in variants:
        log.info("ablation: variant %s", label(v))
        res = run_backtest(features, forecaster, fcfg, variant=label(v), calendar=calendar,
                           cache_dir=out / "cache", min_origin=min_origin, seed=cfg.evaluation.seed)
        results[label(v)] = res
        rows[label(v)] = _row(res, features, scfg, run_schedules)

    ref = results[label(REFERENCE)]
    y = ref.realized_cum[:, -1]
    pl_ref = pinball(y, ref.cum_q[:, -1])
    for name, res in results.items():
        dm = diebold_mariano(pinball(y, res.cum_q[:, -1]), pl_ref)
        rows[name]["dm_vs_joint_po_stat"] = dm["stat"]
        rows[name]["dm_vs_joint_po_p"] = dm["p_value"]

    bl = baseline_forecasts(ref.windows.contexts, ref.windows.horizon)
    rvar = ref.windows.realized_rv[:, -1] ** 2
    for name in BASELINES:
        q = bl[name]["cum_q"][:, -1]
        dm = diebold_mariano(pinball(y, q), pl_ref)
        rows[name] = {
            "windows": ref.windows.n,
            "directional_accuracy": float("nan"),  # zero-median baselines make no directional call
            "coverage_cum": coverage(y, q[:, 0], q[:, 8]),
            "pinball_cum": float(pinball(y, q).mean()),
            "var_exceedance_cum": var_exceedance(y, q[:, 0]),
            "qlike_rv": float(qlike(rvar, np.maximum(bl[name]["sigma_h"], 1e-8) ** 2).mean()),
            "signal_sharpe": float("nan"),
            "seconds": 0.0,
            "dm_vs_joint_po_stat": dm["stat"],
            "dm_vs_joint_po_p": dm["p_value"],
        }
    table = pd.DataFrame(rows).T
    table.index.name = "model"
    ref_pinball = float(table.loc[label(REFERENCE), "pinball_cum"])
    table["pinball_skill_vs_joint_po"] = 1.0 - table["pinball_cum"].astype(float) / ref_pinball
    table.to_csv(out / "ablation.csv")

    sweep_rows = {}
    for length in sweep:
        log.info("ablation: context %d (%s)", length, main_variant)
        res = run_backtest(features, forecaster, dataclasses.replace(fcfg, context_len=length), variant=main_variant,
                           calendar=calendar, cache_dir=out / "cache", min_origin=min_origin, seed=cfg.evaluation.seed)
        sweep_rows[length] = _row(res, features, scfg, run_schedules)
    sweep_table = pd.DataFrame(sweep_rows).T
    sweep_table.index.name = "context_len"
    sweep_table.to_csv(out / "context_sweep.csv")

    ticker = cfg.data.ticker
    plotting.metric_bars(
        table,
        [("pinball_skill_vs_joint_po", "Pinball skill vs joint_po (higher = better)", None, "{:+.1%}"),
         ("coverage_cum", "p10-p90 coverage (target 80%)", 0.8, "{:.1%}"),
         ("var_exceedance_cum", "VaR exceedance (target 10%)", 0.1, "{:.1%}"),
         ("qlike_rv", "QLIKE, 5-day RV (lower = better)", None, "{:.3f}")],
        out / "ablation.png",
        title=f"{ticker}: ablation on {ref.windows.n} common windows (highlight: {main_variant})",
        highlight=main_variant,
    )
    plotting.context_sweep_plot(sweep_table, out / "context_sweep.png",
                                title=f"{ticker}: context length sweep ({main_variant}, {ref.windows.n} common windows)")
    return {
        "common_windows": ref.windows.n,
        "first_origin": str(ref.windows.origin_dates[0].date()),
        "reference": label(REFERENCE),
        "variants": table.to_dict(orient="index"),
        "context_sweep": sweep_table.to_dict(orient="index"),
    }
