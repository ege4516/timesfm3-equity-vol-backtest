"""NYSE trading calendar and known-in-advance (past_future) covariates for TimesFM 3.0.

Channels (one value per trading day, covering the context and the forecast horizon):
  dow        day of week / 4
  month_end  last trading day of the month
  opex       monthly options expiration: 3rd Friday, or the trading day before it on a holiday
  fomc       scheduled FOMC statement days (src/static/fomc_dates.csv, from federalreserve.gov).
             Unscheduled/emergency meetings are excluded: they were not known in advance.
  earnings   first session that can react to the company's earnings release (same day for a
             pre-market release, next session for an after-close one). Companies announce
             report dates weeks ahead, so the date is known over a 5-day horizon.

Only dates enter these channels, never prices, so they cannot leak price information.
Backtest horizons use the realised trading days; live forecasts use the NYSE holiday rules
below (ad-hoc closures such as national days of mourning are not predicted).
"""

from __future__ import annotations

import logging
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    GoodFriday,
    Holiday,
    USLaborDay,
    USMartinLutherKingJr,
    USMemorialDay,
    USPresidentsDay,
    USThanksgivingDay,
    nearest_workday,
    sunday_to_monday,
)

log = logging.getLogger(__name__)

FOMC_FILE = Path(__file__).parent / "static" / "fomc_dates.csv"
CHANNELS = ("dow", "month_end", "opex", "fomc", "earnings")


class NYSEHolidayCalendar(AbstractHolidayCalendar):
    rules = [
        Holiday("NewYearsDay", month=1, day=1, observance=sunday_to_monday),  # no Friday close for a Saturday
        USMartinLutherKingJr,
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
        Holiday("IndependenceDay", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


def nyse_holidays(start, end) -> pd.DatetimeIndex:
    return NYSEHolidayCalendar().holidays(start=pd.Timestamp(start), end=pd.Timestamp(end))


def trading_days_after(last: pd.Timestamp, n: int) -> pd.DatetimeIndex:
    """The next n NYSE sessions after `last` (rule-based; ad-hoc closures not included)."""
    last = pd.Timestamp(last).normalize()
    holidays = nyse_holidays(last, last + pd.Timedelta(days=3 * n + 30))
    days = pd.bdate_range(last + pd.Timedelta(days=1), periods=n + 20, freq="C", holidays=list(holidays))
    return days[:n]


def fomc_dates() -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.read_csv(FOMC_FILE, parse_dates=["date"])["date"])


def opex_dates(days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Monthly expiration per month spanned by `days`: 3rd Friday, moved earlier on a holiday."""
    out = []
    months = pd.period_range(days[0], days[-1], freq="M")
    for m in months:
        third_friday = pd.date_range(m.start_time, m.end_time, freq="W-FRI")[2]
        candidates = days[days <= third_friday]
        if len(candidates) and candidates[-1].to_period("M") == m:
            out.append(candidates[-1])
    return pd.DatetimeIndex(out)


def earnings_reaction_days(ticker: str, cache_dir: str | Path = "data/cache", limit: int = 64,
                           retries: int = 3, prefer_cached: bool = False) -> pd.DatetimeIndex | None:
    """Earnings release dates mapped to the first reacting session (None if unavailable).

    Retries with exponential back-off: a failure here is usually Yahoo rate limiting, not a
    property of the company, so it should not silently shrink an experiment's sample.
    prefer_cached reuses the most recent cached file of any date (to reproduce an earlier run).
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe = "".join(ch if ch.isalnum() else "_" for ch in ticker)
    path = cache_dir / f"{safe}_earnings_{datetime.now():%Y%m%d}.csv"
    if prefer_cached:
        cached = sorted(cache_dir.glob(f"{safe}_earnings_*.csv"))
        if cached:
            path = cached[-1]
    if path.exists():
        stamps = pd.to_datetime(pd.read_csv(path)["timestamp"], utc=True)
    else:
        import yfinance as yf

        df, last_error = None, None
        for attempt in range(retries):
            try:
                df = yf.Ticker(ticker).get_earnings_dates(limit=limit)
                if df is not None and not df.empty:
                    break
                last_error = "empty response"
            except Exception as exc:
                last_error = exc
            time.sleep(2 ** (attempt + 1))
        if df is None or df.empty:
            log.warning("earnings dates for %s unavailable after %d attempts (%s)", ticker, retries, last_error)
            return None
        stamps = pd.to_datetime(pd.Series(df.index), utc=True)
        pd.DataFrame({"timestamp": stamps.astype(str)}).to_csv(path, index=False)
    local = stamps.dt.tz_convert("America/New_York")
    reaction = []
    for ts in local:
        day = pd.Timestamp(ts.date())
        after_close = ts.hour >= 12
        reaction.append((day, after_close))
    # Map onto sessions: an after-close release (or a non-trading day) reacts next session.
    start = min(d for d, _ in reaction) - pd.Timedelta(days=10)
    end = max(d for d, _ in reaction) + pd.Timedelta(days=10)
    sessions = pd.bdate_range(start, end, freq="C", holidays=list(nyse_holidays(start, end)))
    out = []
    for day, after_close in reaction:
        pos = sessions.searchsorted(day, side="right" if after_close else "left")
        if pos < len(sessions):
            out.append(sessions[pos])
    return pd.DatetimeIndex(sorted(set(out)))


def calendar_features(
    days: pd.DatetimeIndex,
    earnings: pd.DatetimeIndex | None,
    fomc: pd.DatetimeIndex | None = None,
) -> pd.DataFrame:
    """Covariate frame on trading days `days` (may extend past the data into the future)."""
    days = pd.DatetimeIndex(days)
    fomc = fomc_dates() if fomc is None else fomc
    nxt = trading_days_after(days[-1], 1)
    following = days[1:].append(nxt)
    frame = pd.DataFrame(index=days)
    frame["dow"] = days.day_of_week / 4.0
    frame["month_end"] = (following.month != days.month).astype(float)
    frame["opex"] = days.isin(opex_dates(days)).astype(float)
    frame["fomc"] = days.isin(fomc).astype(float)
    if earnings is not None:
        frame["earnings"] = days.isin(earnings).astype(float)
    return frame


def build_calendar(
    trading_days: pd.DatetimeIndex,
    ticker: str,
    horizon: int,
    cache_dir: str | Path = "data/cache",
    use_earnings: bool = True,
    prefer_cached_earnings: bool = False,
) -> tuple[pd.DataFrame, bool]:
    """Calendar covariates for the data's sessions plus the next `horizon` sessions.

    Returns (frame, earnings_available). The frame covers trading_days followed by
    `horizon` rule-based future sessions (needed only by the live forecast).
    """
    future = trading_days_after(trading_days[-1], horizon)
    days = pd.DatetimeIndex(trading_days).append(future)
    if not use_earnings:
        earnings = None
    elif prefer_cached_earnings:
        earnings = earnings_reaction_days(ticker, cache_dir, prefer_cached=True)
    else:
        earnings = earnings_reaction_days(ticker, cache_dir)
    if earnings is not None and not days.isin(earnings).any():
        log.warning("no earnings dates fall inside the data range for %s; dropping the channel", ticker)
        earnings = None
    return calendar_features(days, earnings), earnings is not None
