"""NYSE calendar rules and the known-in-advance calendar covariates."""

from __future__ import annotations

import pandas as pd

from src.market_calendar import calendar_features, fomc_dates, nyse_holidays, opex_dates, trading_days_after

NYSE_2026 = ["2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25", "2026-06-19",
             "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25"]


def _sessions(start: str, end: str) -> pd.DatetimeIndex:
    return pd.bdate_range(start, end, freq="C", holidays=list(nyse_holidays(start, end)))


def test_nyse_holidays_2026():
    assert [str(d.date()) for d in nyse_holidays("2026-01-01", "2026-12-31")] == NYSE_2026


def test_saturday_new_year_has_no_friday_close():
    assert pd.Timestamp("2021-12-31") not in nyse_holidays("2021-12-01", "2022-01-31")


def test_trading_days_after_skips_holidays():
    days = trading_days_after(pd.Timestamp("2026-12-23"), 4)
    assert [str(d.date()) for d in days] == ["2026-12-24", "2026-12-28", "2026-12-29", "2026-12-30"]


def test_opex_moves_before_a_friday_holiday():
    sessions = _sessions("2026-05-01", "2026-07-31")
    opex = [str(d.date()) for d in opex_dates(sessions)]
    assert opex == ["2026-05-15", "2026-06-18", "2026-07-17"]  # 2026-06-19 is Juneteenth


def test_calendar_features_channels():
    sessions = _sessions("2026-05-01", "2026-06-30")
    cal = calendar_features(sessions, earnings=pd.DatetimeIndex(["2026-05-01"]))
    assert list(cal.columns) == ["dow", "month_end", "opex", "fomc", "earnings"]
    assert cal.loc["2026-05-29", "month_end"] == 1.0  # May 31 is a Sunday
    assert cal.loc["2026-06-30", "month_end"] == 1.0  # last row: uses the next NYSE session
    assert cal.loc["2026-06-17", "fomc"] == 1.0
    assert cal.loc["2026-05-01", "earnings"] == 1.0
    assert cal["dow"].between(0, 1).all() and cal.notna().all().all()


def test_fomc_file_has_eight_meetings_a_year():
    counts = fomc_dates().year.value_counts().sort_index()
    assert counts.loc[2015:2027].eq(8).all()
    assert pd.Timestamp("2020-03-15") not in fomc_dates()  # emergency meeting: not known in advance
