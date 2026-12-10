"""Market data download, caching, calendar alignment and leak-free feature engineering.

Every transformation here is trailing (diff, rolling window ending at t, as-of join, ffill),
so build_features(raw truncated at t) equals build_features(raw) up to t. tests check this.
"""

from __future__ import annotations

import logging
import re
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .config import COVARIATE_SYMBOLS, PAST_ONLY_COLS, TARGET_COLS

log = logging.getLogger(__name__)

NY = ZoneInfo("America/New_York")
OHLCV = ["Open", "High", "Low", "Close", "Volume"]


class DataError(RuntimeError):
    """Raised when market data cannot be obtained or is unusable."""


# --------------------------------------------------------------------------- download


def resolve_date_range(years: int, end: str | date | None = None) -> tuple[date, date]:
    """Return (start, end) dates; end defaults to today in New York."""
    end_d = pd.Timestamp(end).date() if end is not None else datetime.now(NY).date()
    start_d = (pd.Timestamp(end_d) - pd.DateOffset(years=years)).date()
    return start_d, end_d


def _cache_path(cache_dir: Path, symbol: str, start: date, end: date) -> Path:
    safe = re.sub(r"[^A-Za-z0-9]+", "_", symbol).strip("_") or "SYMBOL"
    return cache_dir / f"{safe}_{start:%Y%m%d}_{end:%Y%m%d}.csv"


def _cache_is_fresh(path: Path, end: date, now: datetime | None = None) -> bool:
    """A cache for a range ending today is stale if written before today's close and it is now after it."""
    now = now or datetime.now(NY)
    if end < now.date():
        return True
    written = datetime.fromtimestamp(path.stat().st_mtime, NY)
    close_today = now.replace(hour=16, minute=30, second=0, microsecond=0)
    return not (written < close_today <= now)


def _normalise_download(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Flatten yfinance output into a tz-naive daily frame with OHLCV (+ split column)."""
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        levels = [list(map(str, df.columns.get_level_values(i))) for i in range(df.columns.nlevels)]
        # Keep the level that holds the field names (Open/Close/...).
        field_level = next(
            (i for i, values in enumerate(levels) if "Close" in values), 0
        )
        df = df.copy()
        df.columns = df.columns.get_level_values(field_level)
        df = df.loc[:, ~df.columns.duplicated()]
    keep = [c for c in OHLCV + ["Stock Splits"] if c in df.columns]
    df = df[keep].copy()
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_convert(NY).tz_localize(None)
    df.index = idx.normalize()
    df.index.name = "date"
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df[df["Close"].notna() & (df["Close"] > 0)]
    return df


def download_ohlcv(
    symbol: str,
    start: date,
    end: date,
    cache_dir: str | Path = "data/cache",
    refresh: bool = False,
    retries: int = 3,
) -> pd.DataFrame:
    """Download split/dividend-adjusted daily OHLCV via yfinance, cached as CSV."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = _cache_path(cache_dir, symbol, start, end)
    if path.exists() and not refresh and _cache_is_fresh(path, end):
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        df.index.name = "date"
        log.info("loaded %s from cache (%d rows)", symbol, len(df))
        return df

    import yfinance as yf

    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            raw = yf.download(
                symbol,
                start=start.isoformat(),
                end=(end + timedelta(days=1)).isoformat(),  # yfinance end is exclusive
                auto_adjust=True,
                actions=True,
                progress=False,
                threads=False,
                multi_level_index=False,
            )
            df = drop_incomplete_last_bar(_normalise_download(raw, symbol))  # never cache a partial day
            if not df.empty:
                df.to_csv(path)
                log.info("downloaded %s (%d rows)", symbol, len(df))
                return df
            last_error = DataError(f"empty response for {symbol}")
        except Exception as exc:  # network errors, rate limits, parser changes
            last_error = exc
        wait = 2**attempt
        log.warning("download of %s failed (attempt %d/%d): %s; retrying in %ss",
                    symbol, attempt + 1, retries, last_error, wait)
        time.sleep(wait)
    raise DataError(
        f"Could not download {symbol} from Yahoo Finance after {retries} attempts: {last_error}. "
        "Check the ticker symbol and your network; Yahoo may also be rate limiting (try again later)."
    )


def drop_incomplete_last_bar(df: pd.DataFrame, now: datetime | None = None) -> pd.DataFrame:
    """Drop today's bar if the US session has not closed yet (it would be a partial day)."""
    if df.empty:
        return df
    now = now or datetime.now(NY)
    last = df.index[-1].date()
    if last > now.date() or (last == now.date() and (now.hour, now.minute) < (16, 30)):
        return df.iloc[:-1]
    return df


def load_raw(
    ticker: str,
    start: date,
    end: date,
    cache_dir: str | Path = "data/cache",
    refresh: bool = False,
) -> dict[str, pd.DataFrame]:
    """Download the target stock plus the covariate series (VIX, 10y yield, SPY)."""
    raw = {"stock": download_ohlcv(ticker, start, end, cache_dir, refresh)}
    for key, symbol in COVARIATE_SYMBOLS.items():
        raw[key] = download_ohlcv(symbol, start, end, cache_dir, refresh)
    return {k: drop_incomplete_last_bar(v) for k, v in raw.items()}


# --------------------------------------------------------------------------- features


def _asof(series: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """Last known value at or before each date of `index` (forward fill only, never backward)."""
    series = series[~series.index.duplicated(keep="last")].sort_index()
    union = series.index.union(index)
    return series.reindex(union).ffill().reindex(index)


def _fix_split_volume(stock: pd.DataFrame, report: dict) -> pd.DataFrame:
    """Rescale pre-split volume when Yahoo's volume is not split-adjusted.

    Only the log-volume change on the split day is affected (a constant factor before the
    split cancels out in every other daily change), so this cannot leak future information.
    """
    stock = stock.copy()
    stock["Volume"] = stock["Volume"].astype(float)  # rescaling writes floats; pandas 3 will not upcast ints
    report["splits"] = []
    if "Stock Splits" not in stock.columns:
        return stock
    splits = stock["Stock Splits"].fillna(0.0)
    volume = stock["Volume"].astype(float).clip(lower=1.0)
    for day, ratio in splits[splits > 0].items():
        pos = stock.index.get_loc(day)
        if pos == 0 or ratio == 1:
            continue
        jump = float(np.log(volume.iloc[pos] / volume.iloc[pos - 1]))
        adjusted = jump > 0.75 * np.log(ratio) if ratio > 1 else jump < 0.75 * np.log(ratio)
        if adjusted:
            stock.iloc[:pos, stock.columns.get_loc("Volume")] = (
                stock["Volume"].iloc[:pos].astype(float) * ratio
            )
            volume = stock["Volume"].astype(float).clip(lower=1.0)
        report["splits"].append(
            {"date": str(day.date()), "ratio": float(ratio), "log_volume_jump": round(jump, 3),
             "volume_rescaled": bool(adjusted)}
        )
        if adjusted:
            log.warning("volume on %s jumped by %.2f log points at a %.0f:1 split; "
                        "rescaled earlier volume", day.date(), jump, ratio)
    return stock


RV_ESTIMATORS = ("close", "gkyz")
_GK_C = 2.0 * np.log(2.0) - 1.0


def gkyz_variance(stock: pd.DataFrame, report: dict | None = None) -> pd.Series:
    """Daily Garman-Klass-Yang-Zhang variance, including the overnight gap.

    s2_t = ln(O_t/C_{t-1})^2 + 0.5 ln(H_t/L_t)^2 - (2 ln 2 - 1) ln(C_t/O_t)^2
    High/Low are widened to contain Open/Close, which makes the estimator non-negative.
    Rows with non-positive prices fall back to the squared close-to-close return.
    """
    o, h, l, c = (stock[col].astype(float) for col in ("Open", "High", "Low", "Close"))
    prev_c = c.shift(1)
    h_adj = pd.concat([h, o, c], axis=1).max(axis=1)
    l_adj = pd.concat([l, o, c], axis=1).min(axis=1)
    valid = (o > 0) & (h_adj > 0) & (l_adj > 0) & (c > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        s2 = (np.log(o / prev_c) ** 2 + 0.5 * np.log(h_adj / l_adj) ** 2 - _GK_C * np.log(c / o) ** 2)
        fallback = np.log(c / prev_c) ** 2
    s2 = s2.where(valid, fallback)
    if report is not None:
        report["zero_range_share"] = float(np.mean((h == l).to_numpy()))
        report["ohlc_fallback_days"] = int((~valid).sum())
    return s2


def build_features(
    raw: dict[str, pd.DataFrame],
    rv_window: int = 5,
    drop_spy: bool = False,
    report: dict | None = None,
    rv_estimator: str = "close",
) -> pd.DataFrame:
    """Align everything on the stock's trading calendar and compute targets + covariates.

    Columns: open, close, ret, rv5, var_gk, vix, vol_chg, vix_chg, tnx_chg, spy_ret (spy_ret
    omitted when drop_spy=True, e.g. when the target itself is SPY). rv5 is the trailing
    rv_window-day realised volatility from squared close-to-close returns ("close") or from
    the GKYZ daily variance ("gkyz"); var_gk and vix (level) are always included.
    """
    if rv_estimator not in RV_ESTIMATORS:
        raise ValueError(f"rv_estimator must be one of {RV_ESTIMATORS}")
    report = report if report is not None else {}
    stock = _fix_split_volume(raw["stock"].sort_index(), report)
    idx = stock.index
    close = stock["Close"].astype(float)
    volume = stock["Volume"].astype(float).clip(lower=1.0)

    out = pd.DataFrame(index=idx)
    out["open"] = stock["Open"].astype(float)
    out["close"] = close
    out["ret"] = np.log(close / close.shift(1))
    out["var_gk"] = gkyz_variance(stock, report)
    if rv_estimator == "gkyz":
        out["rv5"] = np.sqrt(out["var_gk"].rolling(rv_window, min_periods=rv_window).sum())
    else:
        out["rv5"] = np.sqrt((out["ret"] ** 2).rolling(rv_window, min_periods=rv_window).sum())
    out["vol_chg"] = np.log(volume / volume.shift(1))

    ffilled = {}
    levels = {}
    for key in ("vix", "tnx", "spy"):
        series = raw[key]["Close"].astype(float)
        levels[key] = _asof(series, idx)
        ffilled[key] = int((~idx.isin(series.index)).sum())
    out["vix"] = levels["vix"]
    out["vix_chg"] = np.log(levels["vix"]).diff()
    out["tnx_chg"] = levels["tnx"].diff()  # yield points; a difference, not a log change
    out["spy_ret"] = np.log(levels["spy"]).diff()

    feature_cols = (list(TARGET_COLS) + ["var_gk", "vix"]
                    + [c for c in PAST_ONLY_COLS if not (drop_spy and c == "spy_ret")])
    if drop_spy:
        out = out.drop(columns=["spy_ret"])

    complete = out[feature_cols].notna().all(axis=1)
    if not complete.any():
        raise DataError("No date has every feature available; check the downloaded series.")
    first = complete.idxmax()
    out = out.loc[first:]
    if out[feature_cols].isna().any().any():
        bad = out[feature_cols].isna().sum()
        raise DataError(f"Unexpected NaN after alignment: {bad[bad > 0].to_dict()}")

    report.update(
        {
            "rows": int(len(out)),
            "start": str(out.index[0].date()),
            "end": str(out.index[-1].date()),
            "dropped_leading_rows": int(len(idx) - len(out)),
            "ffilled_days": ffilled,
            "spy_dropped": bool(drop_spy),
            "rv_estimator": rv_estimator,
        }
    )
    return out


def past_only_columns(features: pd.DataFrame) -> list[str]:
    return [c for c in PAST_ONLY_COLS if c in features.columns]
