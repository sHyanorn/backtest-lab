"""Macro series under FRED's ids from the sources FRED republishes, which need no key:
the Federal Reserve Board's H.15 download for daily rates and version 1 of the BLS API
for monthly ones (see D010, D062, D063)."""

import functools
import io
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from enum import StrEnum
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from backtest_lab.data.fetch import FetchError, with_retries
from backtest_lab.data.prices import exchange_today
from backtest_lab.data.quality import MACRO_MAX_AGE
from backtest_lab.data.store import macro_file, write_parquet_atomic
from backtest_lab.engine.metrics import ANNUALIZATION

H15_URL = (
    "https://www.federalreserve.gov/datadownload/Output.aspx?rel=H15&series={}"
    "&lastobs=&from=&to=&filetype=csv&label=include&layout=seriescolumn"
)
BLS_URL = "https://api.bls.gov/publicAPI/v1/timeseries/data/"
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

# The H.15 download of each daily series, its Treasury constant maturities or its daily
# federal funds rate, and the column of the series there (D062)
H15 = {
    "DGS10": ("bf17364827e38702b42a58cf8eaa3f78", "RIFLGFCY10_N.B"),
    "DGS3MO": ("bf17364827e38702b42a58cf8eaa3f78", "RIFLGFCM03_N.B"),
    "DFF": ("c5025f4bbbed155a6f17c587772ed69e", "RIFSPFF_N.D"),
}
# The BLS id of each monthly series; version 1 of the API answers 10 years of up to 25
# series a query and about 25 queries a day (D063)
BLS = {"CPIAUCSL": "CUSR0000SA0", "UNRATE": "LNS14000000"}
BLS_FIRST_YEAR = 1947
BLS_YEARS = 10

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


def observations(series_id: str, dates: pd.DatetimeIndex, values: pd.Series) -> pd.DataFrame:
    """A series' values on `dates`, each with the first date it can be used (D010)."""
    df = pd.DataFrame(
        {
            "series": series_id,
            "date": dates,
            "value": values.astype("float64").to_numpy(),
            "available_date": available_dates(dates, SERIES[series_id]),
        }
    )
    for (sid, obs), released in LATE_RELEASES.items():
        if sid == series_id:
            df.loc[df["date"] == pd.Timestamp(obs), "available_date"] = pd.Timestamp(released)
    return df


def parse_h15(text: str, series_id: str) -> pd.DataFrame:
    """Parse a CSV of the H.15 download: five rows describing the series, a header of
    'Time Period' and their codes, then a row a day, oldest first, with ND where a series
    has no value."""
    raw = pd.read_csv(io.StringIO(text), skiprows=5, na_values=["ND"])
    column = H15[series_id][1]
    if raw.columns[0] != "Time Period" or column not in raw.columns:
        raise ValueError(f"unexpected columns: {list(raw.columns)}")
    raw = raw[["Time Period", column]].dropna()
    dates = pd.DatetimeIndex(pd.to_datetime(raw["Time Period"], format="%Y-%m-%d"))
    return observations(series_id, dates.as_unit("us"), raw[column])


def parse_bls(rows: list[dict[str, Any]], series_id: str) -> pd.DataFrame:
    """Parse the rows of a series that the BLS API answers: a year, a period M01 to M12
    for the months, and a value, which is '-' for a month never published."""
    months = [r for r in rows if re.fullmatch(r"M(0[1-9]|1[0-2])", r["period"])]
    raw = pd.DataFrame(
        {
            "date": pd.to_datetime([f"{r['year']}-{r['period'][1:]}-01" for r in months]),
            "value": pd.to_numeric([r["value"] for r in months], errors="coerce"),
        }
    )
    raw = raw.dropna().sort_values("date")
    return observations(series_id, pd.DatetimeIndex(raw["date"]).as_unit("us"), raw["value"])


def _get(url: str, series_id: str, data: bytes | None = None) -> str:
    """The body at `url`, posting `data` as JSON if given. A refusal (HTTP 403) fails at
    once, since a retry within minutes is refused too (D062)."""
    headers = {"User-Agent": USER_AGENT, "Content-Type": "application/json"}
    request = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=60) as resp:
            body: bytes = resp.read()
    except urllib.error.HTTPError as exc:
        if exc.code == 403:
            host = urllib.parse.urlsplit(url).hostname
            raise FetchError(series_id, f"HTTP 403 Forbidden from {host}") from exc
        raise
    return body.decode("utf-8")


def _bls_years() -> list[tuple[int, int]]:
    """The first and last year of each BLS query: 10 years at a time from 1947 to the
    current year, so 8 queries in 2026 and 9 from 2027."""
    last = exchange_today().year
    return [
        (start, min(start + BLS_YEARS - 1, last))
        for start in range(BLS_FIRST_YEAR, last + 1, BLS_YEARS)
    ]


@functools.cache
def _bls(start: int, end: int) -> dict[str, list[dict[str, Any]]]:
    """The rows of every BLS series from year `start` to `end` in one query, which the
    series share, since the API answers few queries a day. An answer that the day's
    limit is reached fails at once."""
    query = {"seriesid": list(BLS.values()), "startyear": str(start), "endyear": str(end)}
    reply = json.loads(_get(BLS_URL, "BLS", json.dumps(query).encode()))
    if reply["status"] != "REQUEST_SUCCEEDED":
        message = " ".join(reply["message"])
        if "daily threshold" in message:
            raise FetchError(
                "BLS",
                "api.bls.gov allows about 25 queries a day from one address and this address"
                f" has used them; this run needs {len(_bls_years())}, one for each 10 years"
                f" since {BLS_FIRST_YEAR}. Run the update again the next day",
            )
        raise ValueError(f"api.bls.gov answered {reply['status']}: {message}")
    return {s["seriesID"]: s["data"] for s in reply["Results"]["series"]}


# The reason each failed BLS query failed, kept like the answers `_bls` keeps.
_BLS_FAILURES: dict[tuple[int, int], str] = {}


def _bls_retried(start: int, end: int, sleep: Callable[[float], None]) -> dict[str, Any]:
    """`_bls`, sent once more if it fails, and not again in the same run once it has
    failed, since each query counts against the daily limit."""
    if (start, end) not in _BLS_FAILURES:
        try:
            return with_retries(partial(_bls, start, end), "BLS", attempts=2, sleep=sleep)
        except FetchError as exc:
            _BLS_FAILURES[start, end] = exc.reason
    raise FetchError("BLS", _BLS_FAILURES[start, end])


def forget_bls_queries() -> None:
    """Forget the BLS answers and failures kept so far, so the next run sends its queries."""
    _bls.cache_clear()
    _BLS_FAILURES.clear()


def download(series_id: str, sleep: Callable[[float], None] = time.sleep) -> pd.DataFrame:
    """Fetch and parse a series; an error page fails parsing and is retried (D012)."""
    if series_id in H15:
        url = H15_URL.format(H15[series_id][0])
        return with_retries(
            lambda: parse_h15(_get(url, series_id), series_id), series_id, sleep=sleep
        )
    rows: list[dict[str, Any]] = []
    years = _bls_years()
    this_year = years[-1][1]
    for start, end in years:
        try:
            reply = _bls_retried(start, end, sleep)
        except FetchError as exc:
            raise FetchError(series_id, exc.reason) from exc
        # Until its January figures come out, a query of the current year alone may
        # leave the series out or answer it with no rows; an earlier one without rows fails.
        series_rows = reply.get(BLS[series_id], [])
        if not series_rows and start < this_year:
            raise ValueError(f"api.bls.gov sent no rows of {BLS[series_id]} for {start} to {end}")
        rows += series_rows
    return parse_bls(rows, series_id)


def update_series(series_id: str, root: Path) -> None:
    """Refetch the full series into the raw directory `root`; it is small."""
    write_parquet_atomic(download(series_id), macro_file(root, series_id))
