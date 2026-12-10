"""Walk-forward window construction, batched inference and forecast caching.

TimesFM is used zero-shot (frozen weights), so a walk-forward backtest does not need a
sequential loop: every window is built from data up to its own origin only, and all
windows go through the model in one batched call. Leakage is therefore a property of the
window construction, which tests/test_pipeline.py checks by perturbing future data.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from .aggregation import aggregate, price_band
from .config import TARGET_COLS, ForecastConfig
from .data import past_only_columns

log = logging.getLogger(__name__)

VARIANT_SPEC = {
    "uni": dict(univariate=True, use_po=False, use_pf=False, symmetric=False),
    "joint": dict(univariate=False, use_po=False, use_pf=False, symmetric=False),
    "joint_po": dict(univariate=False, use_po=True, use_pf=False, symmetric=False),
    "full": dict(univariate=False, use_po=True, use_pf=True, symmetric=False),
    "full_sym": dict(univariate=False, use_po=True, use_pf=True, symmetric=True),
}


def variant_spec(variant: str) -> dict:
    base = variant.replace("_noearn", "")
    if base not in VARIANT_SPEC:
        raise ValueError(f"unknown variant '{variant}' (choose from {list(VARIANT_SPEC)})")
    return VARIANT_SPEC[base]


@dataclass
class WindowSet:
    """All walk-forward windows. Context rows are [o-L+1, o], targets are [o+1, o+H]."""

    dates: pd.DatetimeIndex
    origins: np.ndarray  # (W,) row positions of the forecast origins
    context_len: int
    horizon: int
    step: int
    contexts: np.ndarray  # (W, 2, L): log-return, RV5
    past_only: np.ndarray  # (W, C_po, L)
    past_only_names: list[str]
    realized_ret: np.ndarray  # (W, H) daily log returns after the origin
    realized_rv: np.ndarray  # (W, H) RV5 after the origin
    p0: np.ndarray  # (W,) close at the origin
    past_future: np.ndarray | None = None  # (W, C_pf, L+H)
    past_future_names: list[str] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.origins)

    @property
    def origin_dates(self) -> pd.DatetimeIndex:
        return self.dates[self.origins]

    @property
    def target_end_positions(self) -> np.ndarray:
        return self.origins + self.horizon

    @property
    def target_dates(self) -> np.ndarray:
        pos = self.origins[:, None] + np.arange(1, self.horizon + 1)[None, :]
        return self.dates.values[pos]

    def subset(self, mask: np.ndarray) -> "WindowSet":
        pf = self.past_future[mask] if self.past_future is not None else None
        return WindowSet(self.dates, self.origins[mask], self.context_len, self.horizon, self.step,
                         self.contexts[mask], self.past_only[mask], self.past_only_names,
                         self.realized_ret[mask], self.realized_rv[mask], self.p0[mask],
                         pf, self.past_future_names)


def _slices(matrix: np.ndarray, starts: np.ndarray, length: int) -> np.ndarray:
    """matrix (C, N) -> (W, C, length) slices starting at each position in `starts`."""
    view = sliding_window_view(matrix, length, axis=1)  # (C, N-length+1, length)
    return np.ascontiguousarray(np.transpose(view[:, starts, :], (1, 0, 2)))


def make_windows(
    features: pd.DataFrame,
    context_len: int,
    horizon: int,
    step: int,
    calendar: pd.DataFrame | None = None,
    min_origin: int | None = None,
    origin_positions: np.ndarray | None = None,
) -> WindowSet:
    """Build windows aligned from the end so the most recent complete window is included.

    origin_positions overrides the end-aligned grid (used to put every ticker on one common
    date grid); positions that leave too little context or horizon are dropped.
    """
    n = len(features)
    last = n - 1 - horizon
    first = max(context_len - 1, min_origin or 0)
    if last < first:
        raise ValueError(
            f"not enough data: {n} rows for context {context_len} + horizon {horizon}"
        )
    if origin_positions is not None:
        origins = np.unique(np.asarray(origin_positions, dtype=np.int64))
        origins = origins[(origins >= first) & (origins <= last)]
        if len(origins) == 0:
            raise ValueError("no usable origin in origin_positions")
    else:
        origins = np.arange(last, first - 1, -step)[::-1].astype(np.int64)

    targets = features[list(TARGET_COLS)].to_numpy(np.float32).T  # (2, N)
    po_names = past_only_columns(features)
    past_only = features[po_names].to_numpy(np.float32).T  # (C, N)

    starts = origins - context_len + 1
    contexts = _slices(targets, starts, context_len)
    po = _slices(past_only, starts, context_len)

    ret = features["ret"].to_numpy(np.float64)
    rv = features["rv5"].to_numpy(np.float64)
    tpos = origins[:, None] + np.arange(1, horizon + 1)[None, :]
    realized_ret = ret[tpos]
    realized_rv = rv[tpos]
    p0 = features["close"].to_numpy(np.float64)[origins]

    pf, pf_names = None, []
    if calendar is not None:
        cal = calendar.reindex(features.index)
        if cal.isna().any().any():
            raise ValueError("calendar covariates must cover every feature date")
        pf_names = list(cal.columns)
        pf = _slices(cal.to_numpy(np.float32).T, starts, context_len + horizon)

    # Ordering invariants: the context ends exactly at the origin, targets start after it.
    assert np.array_equal(contexts[:, 0, -1], targets[0, origins])
    assert (tpos[:, 0] == origins + 1).all() and (tpos[:, -1] < n).all()

    return WindowSet(features.index, origins, context_len, horizon, step, contexts, po, po_names,
                     realized_ret, realized_rv, p0, pf, pf_names)


def make_live_window(
    features: pd.DataFrame,
    context_len: int,
    horizon: int,
    future_calendar: pd.DataFrame | None = None,
) -> dict:
    """Single window ending at the latest close, for the forward-looking (live) forecast."""
    if len(features) < context_len:
        raise ValueError("not enough data for a live window")
    tail = features.iloc[-context_len:]
    window = {
        "origin_date": features.index[-1],
        "p0": float(features["close"].iloc[-1]),
        "context": tail[list(TARGET_COLS)].to_numpy(np.float32).T,
        "past_only": tail[past_only_columns(features)].to_numpy(np.float32).T,
        "past_future": None,
    }
    if future_calendar is not None:
        window["past_future"] = future_calendar.to_numpy(np.float32).T  # (C_pf, L+H)
    return window


# --------------------------------------------------------------------------- inference


def _cache_key(windows: WindowSet, variant: str, forecaster, horizon: int) -> str:
    spec = variant_spec(variant)
    h = hashlib.sha256()
    h.update(windows.contexts.tobytes())
    if spec["use_po"]:
        h.update(windows.past_only.tobytes())
    if spec["use_pf"] and windows.past_future is not None:
        h.update(windows.past_future.tobytes())
    try:
        from importlib.metadata import version

        tfm = version("timesfm")
    except Exception:
        tfm = "unknown"
    meta = dict(variant=variant, model=forecaster.name, checkpoint=getattr(forecaster, "checkpoint", ""),
                horizon=horizon, timesfm=tfm, channels=windows.past_future_names)
    h.update(json.dumps(meta, sort_keys=True).encode())
    return h.hexdigest()[:16]


def run_forecasts(
    windows: WindowSet,
    forecaster,
    variant: str,
    cache_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Forecast every window in one batched call. Returns (ret_q, rv_q, seconds)."""
    spec = variant_spec(variant)
    if spec["use_pf"] and windows.past_future is None:
        raise ValueError(f"variant '{variant}' needs calendar (past_future) covariates")

    cache_file = None
    if cache_dir is not None and forecaster.name.startswith("timesfm"):
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / f"forecasts_{variant}_{_cache_key(windows, variant, forecaster, windows.horizon)}.npz"
        if cache_file.exists():
            data = np.load(cache_file)
            log.info("loaded cached forecasts %s", cache_file.name)
            return data["ret_q"], data["rv_q"], 0.0

    t0 = time.perf_counter()
    outs = forecaster.predict(
        list(windows.contexts),
        windows.horizon,
        past_only_covariates=list(windows.past_only) if spec["use_po"] else None,
        past_future_covariates=list(windows.past_future) if spec["use_pf"] else None,
        univariate=spec["univariate"],
        symmetric=spec["symmetric"],
    )
    elapsed = time.perf_counter() - t0
    q = np.stack([o.quantiles for o in outs])  # (W, 2, H, 9)
    ret_q, rv_q = q[:, 0], q[:, 1]
    log.info("%s: %d windows in %.1fs (%.1f ms/window)", variant, windows.n, elapsed,
             1000 * elapsed / max(windows.n, 1))
    if cache_file is not None:
        np.savez_compressed(cache_file, ret_q=ret_q, rv_q=rv_q)
    return ret_q, rv_q, elapsed


@dataclass
class BacktestResult:
    windows: WindowSet
    variant: str
    ret_q: np.ndarray  # (W, H, 9) per-step daily log-return quantiles
    rv_q: np.ndarray  # (W, H, 9) RV5 quantiles
    cum_q: np.ndarray  # (W, H, 9) cumulative log-return quantiles (aggregated)
    realized_cum: np.ndarray  # (W, H) realised cumulative log return
    price_q: np.ndarray  # (W, H, 9) price quantiles
    agg_method: str
    seconds: float

    @property
    def median_cum(self) -> np.ndarray:
        return self.cum_q[:, -1, 4]

    @property
    def width_cum(self) -> np.ndarray:
        return self.cum_q[:, -1, 8] - self.cum_q[:, -1, 0]


def run_backtest(
    features: pd.DataFrame,
    forecaster,
    cfg: ForecastConfig,
    variant: str | None = None,
    calendar: pd.DataFrame | None = None,
    cache_dir: Path | None = None,
    min_origin: int | None = None,
    seed: int = 42,
    windows: WindowSet | None = None,
) -> BacktestResult:
    variant = variant or cfg.variant
    if windows is None:
        windows = make_windows(features, cfg.context_len, cfg.horizon, cfg.step,
                               calendar=calendar, min_origin=min_origin)
    ret_q, rv_q, seconds = run_forecasts(windows, forecaster, variant,
                                         cache_dir if cfg.use_cache else None)
    cum_q = aggregate(ret_q, method=cfg.agg_method, n=cfg.n_mc, seed=seed)
    return BacktestResult(
        windows=windows,
        variant=variant,
        ret_q=ret_q,
        rv_q=rv_q,
        cum_q=cum_q,
        realized_cum=np.cumsum(windows.realized_ret, axis=1),
        price_q=price_band(windows.p0, cum_q),
        agg_method=cfg.agg_method,
        seconds=seconds,
    )


def windows_frame(result: BacktestResult) -> pd.DataFrame:
    """One row per window with the core forecast/realisation columns."""
    w = result.windows
    h = w.horizon
    frame = pd.DataFrame(
        {
            "origin": w.origin_dates,
            "target_end": w.dates[w.target_end_positions],
            "close_origin": w.p0,
            "realized_cum_ret": result.realized_cum[:, -1],
            "realized_close": w.p0 * np.exp(result.realized_cum[:, -1]),
            "cum_p10": result.cum_q[:, -1, 0],
            "cum_p50": result.cum_q[:, -1, 4],
            "cum_p90": result.cum_q[:, -1, 8],
            "price_p10": result.price_q[:, -1, 0],
            "price_p50": result.price_q[:, -1, 4],
            "price_p90": result.price_q[:, -1, 8],
            f"rv5_h{h}_p50": result.rv_q[:, -1, 4],
            f"rv5_h{h}_realized": w.realized_rv[:, -1],
        }
    )
    return frame
