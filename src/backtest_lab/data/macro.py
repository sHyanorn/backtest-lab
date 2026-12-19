"""FRED macro series from the keyless fredgraph CSV download (see D007, D010)."""

import io
import time
import urllib.request
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from backtest_lab.data.fetch import with_retries
from backtest_lab.data.quality import MACRO_MAX_AGE
from backtest_lab.data.store import macro_file, write_parquet_atomic
from backtest_lab.engine.metrics import ANNUALIZATION

FREDGRAPH_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"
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


def parse(text: str, series_id: str, freq: Frequency) -> pd.DataFrame:
    """Parse a fredgraph CSV; older files mark missing values with '.'."""
    raw = pd.read_csv(io.StringIO(text), na_values=["."])
    if list(raw.columns) != ["observation_date", series_id]:
        raise ValueError(f"unexpected columns: {list(raw.columns)}")
    raw = raw.dropna()
    dates = pd.DatetimeIndex(pd.to_datetime(raw["observation_date"])).as_unit("us")
    df = pd.DataFrame(
        {
            "series": series_id,
            "date": dates,
            "value": raw[series_id].astype("float64").to_numpy(),
            "available_date": available_dates(dates, freq),
        }
    )
    for (sid, obs), released in LATE_RELEASES.items():
        if sid == series_id:
            df.loc[df["date"] == pd.Timestamp(obs), "available_date"] = pd.Timestamp(released)
    return df


def download(series_id: str, sleep: Callable[[float], None] = time.sleep) -> pd.DataFrame:
    """Fetch and parse a series; an error page fails parsing and is retried. Retries span
    about four minutes, since FRED refuses some requests for minutes at a time (D058)."""
    request = urllib.request.Request(
        FREDGRAPH_URL.format(series_id), headers={"User-Agent": USER_AGENT}
    )

    def call() -> pd.DataFrame:
        with urllib.request.urlopen(request, timeout=60) as resp:
            body: bytes = resp.read()
        return parse(body.decode("utf-8"), series_id, SERIES[series_id])

    return with_retries(call, series_id, base_delay=15.0, sleep=sleep)


def update_series(series_id: str, root: Path) -> None:
    """Refetch the full series into the raw directory `root`; it is small."""
    write_parquet_atomic(download(series_id), macro_file(root, series_id))
