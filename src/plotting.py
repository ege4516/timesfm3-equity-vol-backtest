"""Static charts (PNG). Colors come from the dataviz reference palette in its validated order.

Conventions: one y-axis per panel, thin lines, solid hairline grid, legends for >= 2 series,
colors follow the entity (fixed name -> slot maps), sequential blue ramp for the fan.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS, SURFACE, NEUTRAL = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff", "#9c9c9c"
BLUE = {100: "#cce3fd", 200: "#9dc8f7", 300: "#6aabf1", 400: "#338ced", 700: "#0e3d7e"}

STRATEGY_COLORS = {
    "signal": SERIES[0],
    "buy_hold": SERIES[1],
    "signal_vt": SERIES[2],
    "buy_hold_vt_timesfm": SERIES[3],
    "buy_hold_vt_ewma": SERIES[4],
}
FORECASTER_COLORS = {
    "timesfm": SERIES[0],
    "timesfm_conformal": SERIES[1],
    "ewma": SERIES[2],
    "hist_sim": SERIES[3],
    "rw_histvol": SERIES[4],
    "timesfm_implied": SERIES[5],
    # coverage-by-step bars: same entity -> same hue as in the neighbouring panels
    "timesfm cumulative": SERIES[0],
    "timesfm daily step": BLUE[200],
    "conformal cumulative": SERIES[1],
}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 9,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2,
        "axes.titlecolor": INK,
        "axes.titlesize": 10,
        "axes.titleweight": "semibold",
        "axes.titlelocation": "left",
        "xtick.color": INK2,
        "ytick.color": INK2,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    }
)


def _style(ax, grid_axis: str = "y") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.8)
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.6, linestyle="-")
    ax.set_axisbelow(True)
    ax.tick_params(length=3, width=0.6)


def _date_axis(ax) -> None:
    locator = mdates.AutoDateLocator(minticks=4, maxticks=8)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def _color(name: str, mapping: dict, fallback_index: int) -> str:
    return mapping.get(name, SERIES[fallback_index % len(SERIES)])


# --------------------------------------------------------------------------- fan charts


def fan_chart(
    history: pd.Series,
    origin_date: pd.Timestamp,
    p0: float,
    horizon_dates: pd.DatetimeIndex,
    price_q: np.ndarray,
    path: Path,
    title: str,
    subtitle: str,
    realized: np.ndarray | None = None,
    conformal: np.ndarray | None = None,
) -> Path:
    """price_q: (H, 9) deciles; conformal: optional (H, 2) adjusted p10/p90 prices."""
    fig, ax = plt.subplots(figsize=(9, 4.6))
    _style(ax)
    x = pd.DatetimeIndex([origin_date]).append(pd.DatetimeIndex(horizon_dates))
    q = np.vstack([np.full(price_q.shape[1], p0), price_q])

    bands = [((0, 8), BLUE[100], "p10-p90"), ((1, 7), BLUE[200], "p20-p80"),
             ((2, 6), BLUE[300], "p30-p70"), ((3, 5), BLUE[400], "p40-p60")]
    for (lo, hi), color, label in bands:
        ax.fill_between(x, q[:, lo], q[:, hi], color=color, linewidth=0, label=label)
    ax.plot(x, q[:, 4], color=BLUE[700], linewidth=1.4, label="Median (p50)")
    ax.plot(history.index, history.values, color=INK, linewidth=1.1, label="Close")
    if realized is not None:
        ax.plot(x, np.concatenate([[p0], realized]), color=INK, linewidth=1.1, marker="o",
                markersize=3.5, markerfacecolor=SURFACE, markeredgewidth=1.0, label="Realized")
    if conformal is not None:
        cq = np.vstack([[p0, p0], conformal])
        ax.plot(x, cq[:, 0], color=SERIES[1], linewidth=1.0, linestyle="--", label="Conformal p10/p90")
        ax.plot(x, cq[:, 1], color=SERIES[1], linewidth=1.0, linestyle="--")
    ax.axvline(origin_date, color=AXIS, linewidth=0.8)

    # Selective direct labels: the three band values at the last horizon step.
    for idx, name in ((8, "p90"), (4, "p50"), (0, "p10")):
        ax.annotate(f"{name} {price_q[-1, idx]:,.2f}", (x[-1], price_q[-1, idx]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8, color=INK)
    ax.set_xlim(history.index[0], x[-1] + (x[-1] - x[0]) * 0.35)
    _date_axis(ax)
    ax.set_ylabel("Price (adjusted)")
    ax.set_title(title, pad=22)
    ax.text(0.0, 1.015, subtitle, transform=ax.transAxes, fontsize=8, color=INK2, va="bottom")
    ax.legend(loc="upper left", ncol=2)
    return _save(fig, path)


# --------------------------------------------------------------------------- equity curves


def equity_curves(runs: dict[str, pd.DataFrame], stats: dict[str, dict], path: Path, title: str) -> Path:
    fig, (ax, ax_dd) = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                                    gridspec_kw={"height_ratios": [3, 1.2], "hspace": 0.08})
    _style(ax)
    _style(ax_dd)
    for i, (name, daily) in enumerate(runs.items()):
        color = _color(name, STRATEGY_COLORS, i)
        s = stats.get(name, {})
        label = f"{name}  (Sharpe {s.get('sharpe', float('nan')):.2f}, MaxDD {s.get('max_drawdown', float('nan')):.0%})"
        ax.plot(daily.index, daily["equity"], color=color, linewidth=1.2, label=label)
        dd = daily["equity"] / daily["equity"].cummax() - 1.0
        ax_dd.plot(daily.index, dd * 100, color=color, linewidth=1.0)
    ax.set_yscale("log", base=2)
    ax.yaxis.set_major_locator(mticker.LogLocator(base=2))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}x"))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_ylabel("Growth of 1 (log scale)")
    ax.set_title(title)
    ax.legend(loc="upper left")
    ax_dd.set_ylabel("Drawdown %")
    _date_axis(ax_dd)
    return _save(fig, path)


# --------------------------------------------------------------------------- calibration


def calibration_plot(
    levels: np.ndarray,
    reliability_curves: dict[str, np.ndarray],
    n: int,
    coverage_by_step: dict[str, np.ndarray],
    rolling: dict[str, pd.Series],
    path: Path,
    title: str,
    target: float = 0.8,
) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw={"wspace": 0.28})
    ax_r, ax_c, ax_t = axes
    for ax in axes:
        _style(ax)

    # A: reliability diagram with a binomial 95% band around the diagonal.
    band = 1.96 * np.sqrt(levels * (1 - levels) / max(n, 1))
    ax_r.fill_between(levels, levels - band, levels + band, color=GRID, linewidth=0, label="95% band (ideal)")
    ax_r.plot([0, 1], [0, 1], color=NEUTRAL, linewidth=0.8)
    for i, (name, curve) in enumerate(reliability_curves.items()):
        ax_r.plot(levels, curve, color=_color(name, FORECASTER_COLORS, i), linewidth=1.2, marker="o",
                  markersize=3.5, label=name)
    ax_r.set_xlim(0, 1)
    ax_r.set_ylim(0, 1)
    ax_r.set_xlabel("Nominal quantile level")
    ax_r.set_ylabel("Observed share of outcomes below")
    ax_r.set_title("Reliability, 5-day cumulative return")
    ax_r.legend(loc="upper left")

    # B: p10-p90 coverage by horizon step.
    names = list(coverage_by_step)
    steps = np.arange(1, len(next(iter(coverage_by_step.values()))) + 1)
    width = 0.8 / max(len(names), 1)
    for i, name in enumerate(names):
        ax_c.bar(steps - 0.4 + width * (i + 0.5), coverage_by_step[name], width=width * 0.9,
                 color=_color(name, FORECASTER_COLORS, i), label=name)
    ax_c.axhline(target, color=INK, linewidth=0.9, linestyle="--", label=f"target {target:.0%}")
    ax_c.set_ylim(0, 1)
    ax_c.set_xticks(steps)
    ax_c.set_xlabel("Horizon step (trading days)")
    ax_c.set_ylabel("p10-p90 coverage")
    ax_c.set_title("Band coverage by step")
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)

    # C: rolling coverage of the 5-day band over time.
    for i, (name, series) in enumerate(rolling.items()):
        ax_t.plot(series.index, series.values, color=_color(name, FORECASTER_COLORS, i), linewidth=1.1, label=name)
    ax_t.axhline(target, color=INK, linewidth=0.9, linestyle="--")
    ax_t.set_ylim(0, 1)
    ax_t.set_ylabel("Rolling coverage (20 windows)")
    ax_t.set_title("Coverage over time")
    _date_axis(ax_t)
    if len(rolling) > 1:
        ax_t.legend(loc="lower left")

    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="semibold", color=INK)
    return _save(fig, path)


# --------------------------------------------------------------------------- volatility


def volatility_plot(dates: pd.DatetimeIndex, realized: np.ndarray, forecasts: dict[str, np.ndarray],
                    path: Path, title: str) -> Path:
    """Annualised 5-day volatility: time series plus forecast-vs-realised scatter (<= 3 series)."""
    fig, (ax, ax_s) = plt.subplots(1, 2, figsize=(14, 4.4), gridspec_kw={"width_ratios": [2.2, 1], "wspace": 0.22})
    _style(ax)
    _style(ax_s, grid_axis="both")
    ax.plot(dates, realized * 100, color=INK, linewidth=0.9, label="Realized")
    for i, (name, f) in enumerate(forecasts.items()):
        ax.plot(dates, f * 100, color=_color(name, FORECASTER_COLORS, i), linewidth=1.1, label=name)
    ax.set_ylabel("Annualised vol %")
    ax.set_title("5-day realized vs forecast volatility")
    ax.legend(loc="upper left")
    _date_axis(ax)

    shown = list(forecasts.items())[:3]
    lo = max(min(realized.min(), *(f.min() for _, f in shown)) * 100, 1.0)
    hi = max(realized.max(), *(f.max() for _, f in shown)) * 100
    ax_s.plot([lo, hi], [lo, hi], color=NEUTRAL, linewidth=0.8)
    for i, (name, f) in enumerate(shown):
        ax_s.scatter(f * 100, realized * 100, s=12, color=_color(name, FORECASTER_COLORS, i),
                     edgecolor=SURFACE, linewidth=0.5, alpha=0.8, label=name)
    ax_s.set_xscale("log")
    ax_s.set_yscale("log")
    ax_s.set_xlabel("Forecast (annualised %)")
    ax_s.set_ylabel("Realized (annualised %)")
    ax_s.set_title("Forecast vs realized")
    ax_s.legend(loc="upper left")
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="semibold", color=INK)
    return _save(fig, path)


# --------------------------------------------------------------------------- ablation / universe


def metric_bars(table: pd.DataFrame, metrics: list[tuple], path: Path, title: str,
                highlight: str | None = None) -> Path:
    """Small multiples: one bar panel per metric; rows of `table` are the categories.

    metrics: (column, panel title, reference line or None, value format). The highlighted
    row keeps slot 1 and is the only one labelled; the rest are neutral. Without a
    highlight every bar is slot 1 and labelled when there are few bars. Full values live
    in the CSV/HTML tables.
    """
    n = len(metrics)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.9), gridspec_kw={"wspace": 0.38})
    axes = np.atleast_1d(axes)
    labels = list(table.index.astype(str))
    colors = [SERIES[0] if (highlight is None or lab == highlight) else AXIS for lab in labels]
    show = [lab == highlight if highlight is not None else len(labels) <= 6 for lab in labels]
    for ax, spec in zip(axes, metrics):
        col, panel_title, ref = spec[:3]
        fmt = spec[3] if len(spec) > 3 else "{:.3f}"
        _style(ax)
        values = table[col].to_numpy(dtype=float)
        ax.bar(range(len(labels)), np.nan_to_num(values), color=colors, width=0.7)
        ax.axhline(0, color=AXIS, linewidth=0.8)
        if ref is not None:
            ax.axhline(ref, color=INK, linewidth=0.9, linestyle="--")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=35, ha="right")
        ax.set_title(panel_title)
        if "%" in fmt:
            ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=1))
        finite = values[np.isfinite(values)]
        if finite.size:
            lo, hi = min(finite.min(), 0.0), max(finite.max(), 0.0)
            span = (hi - lo) or 1.0
            for j, v in enumerate(values):
                if np.isfinite(v) and show[j]:
                    ax.annotate(fmt.format(v), (j, v), xytext=(0, 3 if v >= 0 else -3), textcoords="offset points",
                                ha="center", va="bottom" if v >= 0 else "top", fontsize=8, color=INK)
            ax.set_ylim(lo - 0.08 * span, hi + 0.14 * span)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="semibold", color=INK, y=1.02)
    return _save(fig, path)


def ratio_dotplot(ratios: pd.Series, path: Path, title: str, threshold: float = 0.97) -> Path:
    """One dot per ticker: loss ratio model A / model B (left of 1 = A better), sorted."""
    s = ratios.astype(float).sort_values()
    fig, ax = plt.subplots(figsize=(7.5, max(4.0, 0.15 * len(s) + 1.2)))
    _style(ax, grid_axis="x")
    y = np.arange(len(s))
    ax.axvline(1.0, color=NEUTRAL, linewidth=0.9)
    ax.axvline(threshold, color=INK, linewidth=0.9, linestyle="--", label=f"pre-registered threshold {threshold}")
    ax.scatter(s.values, y, s=16, color=SERIES[0], edgecolor=SURFACE, linewidth=0.6, zorder=3, label="ticker")
    ax.set_yticks(y)
    ax.set_yticklabels(s.index, fontsize=6.5)
    ax.set_ylim(-1, len(s))
    ax.set_xlabel("QLIKE ratio (left of 1.0: TimesFM better)")
    better = float((s < 1.0).mean()) if len(s) else float("nan")
    ax.set_title(title, pad=20)
    ax.text(0.0, 1.005, f"{len(s)} tickers; {better:.0%} below 1.0, {float((s <= threshold).mean()):.0%} at or below "
            f"{threshold}", transform=ax.transAxes, fontsize=8, color=INK2, va="bottom")
    ax.legend(loc="lower right")
    return _save(fig, path)


def cumulative_diff_plot(diff: pd.Series, counts: pd.Series, path: Path, title: str) -> Path:
    """Cumulative sum of the cross-sectional mean loss difference, plus tickers per date."""
    fig, (ax, ax_n) = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1], "hspace": 0.08})
    _style(ax)
    _style(ax_n)
    ax.axhline(0, color=NEUTRAL, linewidth=0.9)
    ax.plot(diff.index, diff.cumsum().values, color=SERIES[0], linewidth=1.3)
    ax.set_ylabel("Cumulative mean QLIKE difference")
    ax.set_title(title)
    ax_n.plot(counts.index, counts.values, color=INK2, linewidth=1.0)
    ax_n.set_ylabel("Tickers")
    _date_axis(ax_n)
    return _save(fig, path)


def context_sweep_plot(table: pd.DataFrame, path: Path, title: str) -> Path:
    """Line per metric across context lengths (each metric in its own panel: one axis each)."""
    metrics = [("pinball_cum", "Pinball (lower is better)", None),
               ("coverage_cum", "p10-p90 coverage (target 80%)", 0.8),
               ("directional_accuracy", "Directional accuracy (random 50%)", 0.5)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), gridspec_kw={"wspace": 0.3})
    for ax, (col, panel_title, ref) in zip(axes, metrics):
        _style(ax)
        ax.plot(table.index, table[col].astype(float), color=SERIES[0], linewidth=1.4, marker="o", markersize=4)
        if ref is not None:
            ax.axhline(ref, color=INK, linewidth=0.9, linestyle="--")
            ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=1))
        ax.set_xticks(table.index)
        ax.set_xlabel("Context length (days)")
        ax.set_title(panel_title)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="semibold", color=INK, y=1.03)
    return _save(fig, path)
