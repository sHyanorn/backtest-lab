"""Daily prices from Yahoo Finance (D006) or a CSV file (D050) in a Parquet cache."""

import csv
import math
from collections.abc import Callable, Mapping
from datetime import date, datetime, time
from enum import StrEnum
from pathlib import Path
from typing import NoReturn
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

from backtest_lab.data.fetch import FetchError, with_retries
from backtest_lab.data.store import PRICE_COLUMNS, price_file, write_parquet_together

EXCHANGE_TZ = ZoneInfo("America/New_York")
_YF_COLUMNS = {
    "Open": "open",
    "High": "high",
    "Low": "low",
    "Close": "close",
    "Adj Close": "adj_close",
    "Volume": "volume",
    "Dividends": "dividends",
    "Stock Splits": "splits",
}
# Rows refetched on an incremental update; they must match the cache or the
# history was rewritten by a new split or dividend and is fetched in full.
OVERLAP_ROWS = 10
REL_TOL = 1e-5
CSV_COLUMNS = ("date", "open", "high", "low", "close")
CSV_OPTIONAL = ("volume", "adj close")
# yfinance's prices allow for these; a split is only looked at to see that they do.
CSV_IGNORED = ("dividends", "stock splits", "capital gains")

# The median days between rows from which a file does not hold daily bars (D073)
MIN_DAYS_APART = 5

type Fetcher = Callable[[str, date | None, date], pd.DataFrame]


class UpdateKind(StrEnum):
    FULL = "full"
    INCREMENTAL = "incremental"


def normalize(raw: pd.DataFrame) -> pd.DataFrame:
    """Rename yfinance columns and turn the exchange-local timestamps into trading dates."""
    missing = set(_YF_COLUMNS) - set(raw.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    df = raw[list(_YF_COLUMNS)].rename(columns=_YF_COLUMNS).astype("float64")
    idx = pd.DatetimeIndex(raw.index)
    if idx.tz is not None:
        idx = idx.tz_convert(EXCHANGE_TZ).tz_localize(None)
    df.index = idx.normalize().as_unit("us").rename("date")
    return df.sort_index()


def download(ticker: str, start: date | None, end: date) -> pd.DataFrame:
    """Fetch [start, end) from Yahoo; full history when `start` is None."""

    def call() -> pd.DataFrame:
        t = yf.Ticker(ticker)
        if start is None:
            raw = t.history(period="max", end=end.isoformat(), auto_adjust=False)
        else:
            raw = t.history(start=start.isoformat(), end=end.isoformat(), auto_adjust=False)
        if raw.empty:
            raise ValueError("no rows returned")
        return normalize(raw)

    return with_retries(call, ticker)


def read_csv(path: Path) -> pd.DataFrame:
    """Daily bars from a CSV file in the cached layout (D050).

    The header names the columns date, open, high, low, close and optionally volume and
    adj close, in any order and case; the dividends, stock splits and capital gains that
    yfinance adds are ignored. Each row is a trading day, oldest first, with the date as
    YYYY-MM-DD, a time of 00:00 and a zone after it cut off, and a number in every other
    field; blank rows are skipped, and a last row without any price, as yfinance writes for
    a day that is still open, is NaN. With an adj close, the open, high and low are adjusted
    by its ratio to the close and the close is the adjusted one; without, prices are used as
    given, and a file whose close moves by the ratio of a split on its day is refused, as are
    weekly and monthly bars.
    """

    def refuse(row: int, expected: str) -> NoReturn:
        raise ValueError(f"{path}, row {row}: expected {expected}")

    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        try:
            rows = list(reader)
        except csv.Error as exc:  # such as a field over the csv module's 131072 characters
            raise ValueError(f"{path}, line {reader.line_num}: {exc}") from exc
    header = rows[0] if rows else []
    if header[:1] == ["Price"] and len(rows) > 1 and rows[1][:1] == ["Ticker"]:
        refuse(
            1,
            "one row of names, got yf.download's header over two; write the file with "
            "yf.download(..., multi_level_index=False) or yf.Ticker(...).history()",
        )
    names = [name.lower().replace("_", " ") for name in header]
    known = {*CSV_COLUMNS, *CSV_OPTIONAL, *CSV_IGNORED}
    if not set(CSV_COLUMNS) <= set(names) <= known or len(set(names)) < len(names):
        wanted = f"{', '.join(CSV_COLUMNS)} and optionally {' and '.join(CSV_OPTIONAL)}"
        refuse(1, f"the columns {wanted}, got {','.join(header)!r}")
    last = max((i for i, row in enumerate(rows, start=1) if row), default=0)
    dates: list[date] = []
    bars: list[dict[str, float]] = []
    for row_number, row in enumerate(rows[1:], start=2):
        if not row:
            continue
        if len(row) != len(header):
            refuse(row_number, f"{len(header)} fields, got {len(row)}")
        fields = dict(zip(names, row, strict=True))
        text = fields.pop("date")
        try:
            day_text, _, clock = text.replace("T", " ").partition(" ")
            day = datetime.strptime(day_text, "%Y-%m-%d").date()
            at = time.fromisoformat(clock) if clock else time()
        except ValueError:
            refuse(row_number, f"a date as YYYY-MM-DD, got {text!r}")
        if at.replace(tzinfo=None) != time():
            refuse(
                row_number,
                f"a date, or one at 00:00, got {text!r}, the time of a bar within the day or of "
                "midnight in another zone, whose date is another",
            )
        if dates and day <= dates[-1]:
            refuse(row_number, f"a date after {dates[-1]}, got {text!r}")
        dates.append(day)
        if row_number == last and not any(fields.get(n) for n in (*CSV_COLUMNS[1:], "adj close")):
            bars.append({})
            continue
        bar = {}
        for name, value in fields.items():
            if name in CSV_IGNORED and not (name == "stock splits" and value):
                continue
            try:
                number = float(value)
            except ValueError:
                number = math.nan  # refused below, as are "nan" and "inf"
            if not math.isfinite(number):
                refuse(row_number, f"a number for {name}, got {value!r}")
            bar[name] = number
        split = bar.pop("stock splits", 0.0)
        if bars and "adj close" not in bar and _unadjusted(split, bars[-1]["close"], bar["close"]):
            refuse(
                row_number,
                f"prices adjusted for splits, got a close of {bar['close']:g} after "
                f"{bars[-1]['close']:g} on the day of a split by {split:g}; add an Adj Close "
                "column or adjust the prices before that day",
            )
        bars.append(bar)
    kept = [name for name in names if name not in ("date", *CSV_IGNORED)]
    df = pd.DataFrame(bars, columns=kept, dtype="float64")
    df.index = pd.DatetimeIndex(dates, name="date").as_unit("us")
    apart = df.index.to_series().diff().dt.days.median()
    if apart >= MIN_DAYS_APART:
        raise ValueError(
            f"{path}: expected one row per trading day, got rows that are mostly {apart:.0f} days "
            "apart, as weekly or monthly bars are"
        )
    if "adj close" in df:
        factor = df["adj close"] / df["close"]
        for name in ("open", "high", "low"):
            df[name] *= factor
        df["close"] = df["adj close"]
    df = df.assign(adj_close=df["close"], dividends=0.0, splits=0.0)
    return df.reindex(columns=PRICE_COLUMNS)


def _unadjusted(split: float, before: float, close: float) -> bool:
    """Whether a close moves by about the ratio of a split on its day, nearer to it than to
    no move at all. A split by less than 5 for 4 can pass for a day's move and is not judged."""
    if min(split, before, close) <= 0 or not abs(math.log(split)) > math.log(1.24):
        return False
    return abs(math.log(close / before) + math.log(split)) < abs(math.log(split)) / 2


def save(frames: Mapping[str, pd.DataFrame], root: Path) -> None:
    """Write each ticker's bars to its file under the raw directory `root`, all or none."""
    write_parquet_together({price_file(root, t): _stored(df, t) for t, df in frames.items()})


def _stored(data: pd.DataFrame, ticker: str) -> pd.DataFrame:
    out = data.reset_index()
    out.insert(0, "ticker", ticker)
    return out


def exchange_today() -> date:
    """Today's date in New York; bars from today may be incomplete and are excluded."""
    return datetime.now(EXCHANGE_TZ).date()


def read_cached(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    return df.set_index("date")[PRICE_COLUMNS]


def _consistent(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    cols = ["close", "adj_close"]
    return bool(np.allclose(a[cols].to_numpy(), b[cols].to_numpy(), rtol=REL_TOL, atol=0.0))


def update_ticker(
    ticker: str,
    root: Path,
    *,
    fetch: Fetcher = download,
    end: date | None = None,
    full: bool = False,
) -> UpdateKind:
    """Bring the ticker's file under the raw directory `root` up to date."""
    end = end or exchange_today()
    path = price_file(root, ticker)
    cached = None if full else read_cached(path)
    kind = UpdateKind.FULL
    if cached is None or len(cached) < OVERLAP_ROWS:
        data = fetch(ticker, None, end)
    else:
        start = cached.index[-OVERLAP_ROWS].date()
        recent = fetch(ticker, start, end)
        overlap = cached.index.intersection(recent.index)
        if len(overlap) < OVERLAP_ROWS or not _consistent(cached.loc[overlap], recent.loc[overlap]):
            data = fetch(ticker, None, end)
        else:
            data = pd.concat([cached[cached.index < recent.index[0]], recent])
            kind = UpdateKind.INCREMENTAL
    if data.index.has_duplicates:
        raise FetchError(ticker, "duplicate dates in fetched data")
    save({ticker: data}, root)
    return kind
