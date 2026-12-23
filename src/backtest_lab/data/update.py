"""Fetch all data, run quality checks and write a report.

Usage: python -m backtest_lab.data.update [--data-dir data] [--full]
       python -m backtest_lab.data.update [--data-dir data] --csv FILE [FILE ...]

With --csv, each file's prices are stored under the ticker its name gives (XYZ.csv is
XYZ) and checked instead of fetching, and every warning is printed with the errors; if
any file has an error, none is stored (D050). Exits non-zero if any fetch failed, a CSV
file was refused or any quality check found an error.

CPIAUCSL and UNRATE come from the BLS API, which answers about 25 queries a day from one
address. A run asks it 8 (9 from 2027), so one address can run the update twice a day,
fewer times if others share the address.
"""

import argparse
import json
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd

from backtest_lab.data import macro, prices
from backtest_lab.data.fetch import FetchError
from backtest_lab.data.quality import (
    Issue,
    Severity,
    build_report,
    check_macro,
    check_prices,
    trading_days,
    weekday_gaps,
)
from backtest_lab.data.store import macro_file, price_file, raw_dir
from backtest_lab.data.universe import TICKERS
from backtest_lab.engine.metrics import ANNUALIZATION

PAUSE_SECONDS = 1.0  # between Yahoo requests, to stay under its rate limit
# Rows per weekday above which an import trades at weekends too, about 300 rows a year (D073)
MAX_WEEKDAY_SHARE = 1.15


def _update_price(ticker: str, raw: Path, full: bool) -> prices.UpdateKind:
    return prices.update_ticker(ticker, raw, full=full)


def _reason(exc: Exception) -> str:
    # Any error, including a corrupt cache file or a failed write, is recorded so the
    # remaining sources still update and the report is still written.
    return exc.reason if isinstance(exc, FetchError) else f"{type(exc).__name__}: {exc}"


def run(
    data_dir: Path,
    *,
    full: bool = False,
    tickers: Sequence[str] = TICKERS,
    series: Sequence[str] = tuple(macro.SERIES),
    update_price: Callable[[str, Path, bool], object] = _update_price,
    update_macro: Callable[[str, Path], None] = macro.update_series,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    raw = raw_dir(data_dir)
    macro.forget_bls_queries()  # a second run in one process, as in a notebook, asks again
    failures: dict[str, str] = {}
    for i, ticker in enumerate(tickers):
        if i:
            sleep(PAUSE_SECONDS)
        try:
            kind = update_price(ticker, raw, full)
            print(f"{ticker}: {kind}")
        except Exception as exc:
            failures[ticker] = _reason(exc)
            print(f"{ticker}: FAILED {failures[ticker]}")
    for series_id in series:
        try:
            update_macro(series_id, raw)
            print(f"{series_id}: full")
        except Exception as exc:
            failures[series_id] = _reason(exc)
            print(f"{series_id}: FAILED {failures[series_id]}")

    price_frames: dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        try:
            if (df := prices.read_cached(price_file(raw, ticker))) is not None:
                price_frames[ticker] = df
        except Exception as exc:
            failures.setdefault(ticker, _reason(exc))
    macro_frames: dict[str, pd.DataFrame] = {}
    for series_id in series:
        path = macro_file(raw, series_id)
        try:
            if path.exists():
                macro_frames[series_id] = pd.read_parquet(path)
        except Exception as exc:
            failures.setdefault(series_id, _reason(exc))
    as_of = max(
        (df.index.max() for df in price_frames.values()),
        default=pd.Timestamp(prices.exchange_today()),
    )
    issues = check_prices(price_frames) + check_macro(macro_frames, macro.SERIES, as_of)
    return build_report(issues, failures)


def import_csv(data_dir: Path, files: Sequence[Path]) -> dict[str, Any]:
    """Read and check the prices of every CSV file, then store them if none has an error."""
    frames = {path.stem: prices.read_csv(path) for path in files}
    issues = []
    for ticker, df in frames.items():
        if df["close"].iloc[-1:].isna().any():  # only a last row can lack its close
            detail = "the last row has no close and is left out"
            date = f"{df.index[-1]:%Y-%m-%d}"
            issues.append(Issue("missing_price", Severity.WARNING, ticker, date, detail))
            frames[ticker] = df.iloc[:-1]
    # The dates of the prices already stored are trading days too, so one file's missing
    # days are found; with none stored, a run of weekdays without a file's bar is a gap of
    # that file alone, since such a run can hold holidays.
    stored = {
        path.stem: pd.read_parquet(path, columns=["date"]).set_index("date")
        for path in sorted((raw_dir(data_dir) / "prices").glob("*.parquet"))
    }
    gaps = weekday_gaps(frames)
    calendar = {
        t: days if len(days := trading_days(stored, df)) else gaps.get(t, days)
        for t, df in frames.items()
    }
    # A file that ends before the others covers the range its user chose, such as that of
    # a delisted stock, so it is only a warning here.
    issues += [
        replace(i, severity=Severity.WARNING) if i.check == "stale" else i
        for i in check_prices(frames, calendar)
    ]
    for ticker, df in frames.items():
        first, last = df.index.min(), df.index.max()
        if len(df) and len(df) > MAX_WEEKDAY_SHARE * len(pd.bdate_range(first, last)):
            yearly = 365.25 * len(df) / ((last - first).days + 1)
            detail = (
                f"about {yearly:.0f} rows a year, but yearly figures count {ANNUALIZATION}: "
                "returns, volatility and Sharpe ratios come out too small, and lengths in years "
                "too long"
            )
            issues.append(Issue("rows_per_year", Severity.WARNING, ticker, None, detail))
    # data.update fetches the universe's tickers, so it would replace these prices unseen.
    issues += [
        Issue(
            "universe", Severity.WARNING, t, None, "data.update replaces these prices with Yahoo's"
        )
        for t in frames
        if t in TICKERS
    ]
    report = build_report(issues, {})
    if report["ok"]:
        prices.save(frames, raw_dir(data_dir))
    return report


def main(argv: Sequence[str] | None = None) -> int:
    paragraphs = (__doc__ or "").strip().split("\n\n")
    parser = argparse.ArgumentParser(description=paragraphs[0], epilog=paragraphs[-1])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--full", action="store_true", help="ignore the cache")
    parser.add_argument(
        "--csv", type=Path, nargs="+", metavar="FILE", help="import prices instead of fetching"
    )
    args = parser.parse_args(argv)

    if args.csv:
        try:
            report = import_csv(args.data_dir, args.csv)
        except OSError as exc:
            # str() quotes the path with repr, which doubles each backslash on Windows.
            print(f"{exc.filename}: {exc.strerror}" if exc.filename else exc, file=sys.stderr)
            return 1
        except ValueError as exc:
            print(exc, file=sys.stderr)
            return 1
    else:
        report = run(args.data_dir, full=args.full)
    counts = f"errors: {report['errors']}, warnings: {report['warnings']}"
    if args.csv and not report["ok"]:
        print(f"{counts}, nothing stored")
    else:
        path = args.data_dir / "reports" / "quality.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"{counts}, report: {path}")
    # An import prints its warnings too, such as the jump of a split its prices ignore.
    for issue in report["issues"]:
        if issue["severity"] == "error" or args.csv:
            severity = issue["severity"].upper()
            date = f" {issue['date']}" if issue["date"] else ""
            print(f"{severity} {issue['check']} {issue['symbol']}{date}: {issue['detail']}")
    for source, reason in report["fetch_failures"].items():
        print(f"FETCH FAILED {source}: {reason}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
