"""Macro series from FRED's keyless fredgraph CSV download, except those FRED copies
from the Treasury's daily par yield curve, which come from the Treasury's CSV files (see
D007, D010, D059)."""

import io
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from enum import StrEnum
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from backtest_lab.data.fetch import FetchError, with_retries
from backtest_lab.data.prices import exchange_today
from backtest_lab.data.quality import MACRO_MAX_AGE
from backtest_lab.data.store import macro_file, write_parquet_atomic
from backtest_lab.engine.metrics import ANNUALIZATION

FREDGRAPH_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"
TREASURY_URL = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
    "daily-treasury-rates.csv/{year}/all?type=daily_treasury_yield_curve"
    "&field_tdr_date_value={year}&page&_format=csv"
)
USER_AGENT = "backtest-lab (+https://github.com/sHyanorn/backtest-lab)"


class Frequency(StrEnum):
    DAILY = "daily"
    MONTHLY = "monthly"


SERIES = {
    "DGS10": Frequency.DAILY,  # 10-year Treasury constant maturity
    "DGS3MO": Frequency.DAILY,  # 3-month Treasury constant maturity
    "DFF": Frequency.DAILY,  # effective federal funds rate
    "CPIAUCSL": Frequency.MONTHLY,  # CPI, all urban consumers, seasonally adjusted
    "UNRATE": Frequency.MONTHLY,  # unemployment rate
}

# Series fetched from the Treasury's par yield curve, which publishes them from 1990 in
# one file a year, with the column of each (D059, D060)
TREASURY_COLUMNS = {"DGS3MO": "3 Mo", "DGS10": "10 Yr"}
TREASURY_FIRST_YEAR = 1990

# Monthly releases published after the end of the following month, from ALFRED
# vintages 1998-2026 (D010). October 2025 was never published and is absent.
LATE_RELEASES = {("UNRATE", "2025-09-01"): "2025-11-20"}


def available_dates(dates: pd.DatetimeIndex, freq: Frequency) -> pd.DatetimeIndex:
    """First date a value can be used without look-ahead.

    Daily rates are published the next Federal Reserve business day; a monthly
    value for month M is used from the last day of M+1, after its release,
    except for releases that came later (see D010).
    """
    if freq is Frequency.DAILY:
        if dates.empty:
            return dates
        holidays = USFederalHolidayCalendar().holidays(
            dates.min(), dates.max() + pd.Timedelta(days=14)
        )
        days = np.busday_offset(
            dates.to_numpy().astype("datetime64[D]"),
            1,
            roll="forward",
            holidays=holidays.to_numpy().astype("datetime64[D]"),
        )
        return pd.DatetimeIndex(days).as_unit("us")
    return dates + pd.offsets.MonthEnd(2)


def published(obs: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """The newest observation whose available_date is on or before each of `dates`: its
    date and value, NaN before the first (D010)."""
    obs = obs.sort_values(["available_date", "date"])
    # A release of an older period after a newer one does not replace the newer value.
    obs = obs[obs["date"] >= obs["date"].cummax()]
    merged = pd.merge_asof(
        pd.DataFrame({"t": dates}),
        obs[["available_date", "date", "value"]].astype({"available_date": dates.dtype}),
        left_on="t",
        right_on="available_date",
        direction="backward",
    )
    return pd.DataFrame(
        {"date": merged["date"].to_numpy(), "value": merged["value"].to_numpy()}, index=dates
    )


def cash_rate(series_id: str, obs: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.Series:
    """The daily rate cash earns on the night after each close in `dates`, from a daily
    series of yields in percent a year such as DGS3MO (D052).

    Each night earns the newest yield published by its close, divided by 100 and by the
    252 trading days of a year. Over holidays and missing values the newest yield carries
    forward, for at most the days after which D011 calls a daily series stale; a date with
    no yield observed in those days before it, such as one before the series starts, is
    refused.
    """
    newest = published(obs, dates)
    age = (dates - pd.DatetimeIndex(newest["date"])).days
    limit = MACRO_MAX_AGE[Frequency.DAILY]
    uncovered = ~(age <= limit)
    if uncovered.any():
        raise ValueError(
            f"no {series_id} value from the {limit} days before {dates[uncovered][0]:%Y-%m-%d}; "
            "the cash rate needs one for every price date"
        )
    return (newest["value"] / 100 / ANNUALIZATION).rename(series_id)


def _observations(
    series_id: str, dates: pd.DatetimeIndex, values: pd.Series, freq: Frequency
) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "series": series_id,
            "date": dates,
            "value": values.astype("float64").to_numpy(),
            "available_date": available_dates(dates, freq),
        }
    )
    for (sid, obs), released in LATE_RELEASES.items():
        if sid == series_id:
            df.loc[df["date"] == pd.Timestamp(obs), "available_date"] = pd.Timestamp(released)
    return df


def parse(text: str, series_id: str, freq: Frequency) -> pd.DataFrame:
    """Parse a fredgraph CSV; older files mark missing values with '.'."""
    raw = pd.read_csv(io.StringIO(text), na_values=["."])
    if list(raw.columns) != ["observation_date", series_id]:
        raise ValueError(f"unexpected columns: {list(raw.columns)}")
    raw = raw.dropna()
    dates = pd.DatetimeIndex(pd.to_datetime(raw["observation_date"])).as_unit("us")
    return _observations(series_id, dates, raw[series_id], freq)


def parse_treasury(text: str, series_id: str) -> pd.DataFrame:
    """Parse a year of the Treasury's par yield curve CSV: one row a day, newest first,
    dated MM/DD/YYYY, with a column for each maturity and a blank cell for a missing
    yield."""
    raw = pd.read_csv(io.StringIO(text))
    column = TREASURY_COLUMNS[series_id]
    if raw.columns[0] != "Date" or column not in raw.columns:
        raise ValueError(f"unexpected columns: {list(raw.columns)}")
    raw = raw[["Date", column]].dropna()
    dates = pd.to_datetime(raw["Date"], format="%m/%d/%Y")
    raw = raw.assign(Date=dates).sort_values("Date")
    return _observations(
        series_id, pd.DatetimeIndex(raw["Date"]).as_unit("us"), raw[column], SERIES[series_id]
    )


def _get(url: str, series_id: str) -> str:
    """The body at `url`. A refusal fails at once: FRED refuses every request its cache
    does not hold, so a retry cannot help (D059)."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=60) as resp:
            body: bytes = resp.read()
    except urllib.error.HTTPError as exc:
        if exc.code == 403:
            host = urllib.parse.urlsplit(url).hostname
            raise FetchError(series_id, f"HTTP 403 Forbidden from {host}") from exc
        raise
    return body.decode("utf-8")


def treasury_year(series_id: str, year: int) -> pd.DataFrame:
    """A year of a series from the Treasury's par yield curve. The current year has no
    file (HTTP 404) until its first yields are published, and then no rows."""
    try:
        text = _get(TREASURY_URL.format(year=year), series_id)
    except urllib.error.HTTPError as exc:
        if exc.code != 404 or year != exchange_today().year:
            raise
        text = f'Date,"{TREASURY_COLUMNS[series_id]}"\n'
    return parse_treasury(text, series_id)


def download(series_id: str, sleep: Callable[[float], None] = time.sleep) -> pd.DataFrame:
    """Fetch and parse a series; an error page fails parsing and is retried (D012)."""
    if series_id in TREASURY_COLUMNS:
        years = range(TREASURY_FIRST_YEAR, exchange_today().year + 1)
        frames = [
            with_retries(partial(treasury_year, series_id, year), series_id, sleep=sleep)
            for year in years
        ]
        return pd.concat(frames, ignore_index=True)
    url = FREDGRAPH_URL.format(series_id)
    return with_retries(
        lambda: parse(_get(url, series_id), series_id, SERIES[series_id]), series_id, sleep=sleep
    )


def update_series(series_id: str, root: Path) -> None:
    """Refetch the full series into the raw directory `root`; it is small."""
    write_parquet_atomic(download(series_id), macro_file(root, series_id))
