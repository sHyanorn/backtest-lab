import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from pandas.tseries.holiday import USFederalHolidayCalendar

from backtest_lab.data import update
from backtest_lab.data.fetch import FetchError
from backtest_lab.data.store import connect, load_prices, raw_dir, write_parquet_atomic
from backtest_lab.engine.backtest import Prices
from backtest_lab.strategies import MarketData
from backtest_lab.validation.search import Grid, run_grid
from tests.factories import price_frame, synthetic_market


def _fake_price(fail: set[str]) -> Any:
    def fn(ticker: str, raw: Path, full: bool) -> str:
        if ticker in fail:
            raise FetchError(ticker, "YFRateLimitError: Too Many Requests")
        df = price_frame(seed=len(ticker)).reset_index()
        df.insert(0, "ticker", ticker)
        write_parquet_atomic(df, raw / "prices" / f"{ticker}.parquet")
        return "full"

    return fn


def test_failed_ticker_is_reported_and_others_still_update(tmp_path: Path) -> None:
    pauses: list[float] = []
    report = update.run(
        tmp_path,
        tickers=["SPY", "TLT", "GLD"],
        series=[],
        update_price=_fake_price({"TLT"}),
        sleep=pauses.append,
    )
    assert report["ok"] is False
    assert report["fetch_failures"] == {"TLT": "YFRateLimitError: Too Many Requests"}
    assert sorted(p.stem for p in (tmp_path / "raw" / "prices").iterdir()) == ["GLD", "SPY"]
    assert pauses == [update.PAUSE_SECONDS] * 2


def test_clean_run_is_ok(tmp_path: Path) -> None:
    report = update.run(
        tmp_path, tickers=["SPY"], series=[], update_price=_fake_price(set()), sleep=lambda s: None
    )
    assert report == {"ok": True, "fetch_failures": {}, "errors": 0, "warnings": 0, "issues": []}


@pytest.mark.parametrize(("ok", "code"), [(True, 0), (False, 1)])
def test_main_writes_report_and_sets_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ok: bool, code: int
) -> None:
    report = {"ok": ok, "fetch_failures": {} if ok else {"SPY": "boom"}, "errors": 0}
    report |= {"warnings": 0, "issues": []}
    monkeypatch.setattr(update, "run", lambda data_dir, full: report)
    assert update.main(["--data-dir", str(tmp_path)]) == code
    written = json.loads((tmp_path / "reports" / "quality.json").read_text(encoding="utf-8"))
    assert written == report


def test_macro_failure_and_corrupt_cache_are_reported(tmp_path: Path) -> None:
    (tmp_path / "raw" / "prices").mkdir(parents=True)
    (tmp_path / "raw" / "prices" / "TLT.parquet").write_bytes(b"not parquet")

    def broken_macro(series_id: str, raw: Path) -> None:
        raise FetchError(series_id, "HTTPError: 503")

    report = update.run(
        tmp_path,
        tickers=["SPY", "TLT"],
        series=["DGS10"],
        update_price=lambda t, r, f: _fake_price(set())(t, r, f) if t == "SPY" else "full",
        update_macro=broken_macro,
        sleep=lambda s: None,
    )
    assert report["ok"] is False
    assert set(report["fetch_failures"]) == {"TLT", "DGS10"}
    assert report["fetch_failures"]["DGS10"] == "HTTPError: 503"


def _bars(prices: Prices) -> pd.DataFrame:
    """The CSV layout of SPY's opens and closes, with highs and lows around them."""
    o, c = prices.open["SPY"], prices.close["SPY"]
    return pd.DataFrame(
        {
            "date": pd.DatetimeIndex(c.index).strftime("%Y-%m-%d"),
            "open": o,
            "high": np.maximum(o, c) * 1.01,
            "low": np.minimum(o, c) * 0.99,
            "close": c,
            "volume": 1000.0,
        }
    )


def _import(tmp_path: Path, name: str, text: str) -> int:
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / name).write_text(text, encoding="utf-8", newline="")
    return update.main(["--data-dir", str(tmp_path / "data"), "--csv", str(tmp_path / name)])


def test_a_grid_on_csv_prices_equals_the_grid_on_the_same_prices_in_memory(
    tmp_path: Path,
) -> None:
    prices = synthetic_market(n=300, seed=4).prices
    assert _import(tmp_path, "XYZ.csv", _bars(prices).to_csv(index=False)) == 0
    imported = MarketData(load_prices(connect(raw_dir(tmp_path / "data")), ["XYZ"]))
    in_memory = MarketData(
        Prices(
            open=prices.open.set_axis(["XYZ"], axis=1), close=prices.close.set_axis(["XYZ"], axis=1)
        )
    )
    grid = Grid.of(
        {"fast": [5, 10], "slow": [20, 40], "allow_short": [False, True]}, {"ticker": "XYZ"}
    )
    own = run_grid("ma_crossover", grid, imported, processes=1)
    given = run_grid("ma_crossover", grid, in_memory, processes=1)
    pd.testing.assert_frame_equal(
        own.returns, given.returns, check_exact=True, check_names=False, check_freq=False
    )
    assert own.starts == given.starts


GOOD = "date,open,high,low,close\n2024-01-02,10,11,9,10.5\n2024-01-03,10.5,11,10,10.8\n"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("date,open,high,low\n2024-01-02,10,11,9\n", "row 1: expected the columns"),
        ("date,open,high,low,close,vwap\n2024-01-02,10,11,9,10.5,10\n", "row 1: expected"),
        ("date,open,high,low,close,Close\n2024-01-02,10,11,9,10.5,10\n", "row 1: expected"),
        (
            "Price,Close,High,Low,Open,Volume\nTicker,XYZ,XYZ,XYZ,XYZ,XYZ\nDate,,,,,\n"
            "2024-01-02,10.5,11,9,10,100\n",
            "row 1: expected one row of names, got yf.download's header over two; write the file"
            " with yf.download(..., multi_level_index=False) or yf.Ticker(...).history()",
        ),
        (GOOD + "01/04/2024,10.8,11,10,10.9\n", "row 4: expected a date as YYYY-MM-DD"),
        (GOOD + "2024-02-30,10.8,11,10,10.9\n", "row 4: expected a date as YYYY-MM-DD"),
        (
            GOOD + "2024-01-03 15:00:00+00:00,10.8,11,10,10.9\n",
            "row 4: expected a date, or one at 00:00, got '2024-01-03 15:00:00+00:00', the time"
            " of a bar within the day or of midnight in another zone, whose date is another",
        ),
        (
            "date,open,high,low,close,stock splits\n2024-01-02,20,22,18,20,0\n"
            "2024-01-03,10.2,11,10,10.5,2\n",
            "row 3: expected prices adjusted for splits, got a close of 10.5 after 20 on the day"
            " of a split by 2; add an Adj Close column or adjust the prices before that day",
        ),
        (
            "date,open,high,low,close,stock splits\n2024-01-02,1,1.1,0.9,1,\n"
            "2024-01-03,9.5,11,9,10.4,0.1\n",
            "row 3: expected prices adjusted for splits, got a close of 10.4 after 1 on the day"
            " of a split by 0.1; add an Adj Close column or adjust the prices before that day",
        ),
        (
            "date,open,high,low,close,stock splits\n2024-01-02,1,1.1,0.9,1,two\n",
            "row 2: expected a number for stock splits, got 'two'",
        ),
        (GOOD + "2024-01-04 noon,10.8,11,10,10.9\n", "row 4: expected a date as YYYY-MM-DD"),
        (GOOD + "20240104,10.8,11,10,10.9\n", "row 4: expected a date as YYYY-MM-DD"),
        (GOOD + "2024-01-03,10.8,11,10,10.9\n", "row 4: expected a date after 2024-01-03"),
        (GOOD + "2024-01-04,10.8,11,,10.9\n", "row 4: expected a number for low, got ''"),
        (GOOD + "\n2024-01-04,10.8,11,10\n", "row 5: expected 5 fields, got 4"),
        (
            GOOD + "2024-01-04,,,,\n2024-01-05,10.8,11,10,10.9\n",
            "row 4: expected a number for open",
        ),
        (GOOD + "2024-01-04,,,,10.9\n", "row 4: expected a number for open, got ''"),
        (
            GOOD + "2024-01-04,10.8,11,10,\n2024-01-05,10.8,11,10,10.9\n",
            "row 4: expected a number for close, got ''",
        ),
        (GOOD + "2024-01-04,10.8,11,nan,10.9\n", "row 4: expected a number for low, got 'nan'"),
        (GOOD + "2024-01-04,10.8,11,10,inf\n", "row 4: expected a number for close, got 'inf'"),
        (GOOD + "2024-01-04," + "1" * 131073 + "\n", "line 4: field larger than field limit"),
    ],
)
def test_a_csv_that_breaks_the_format_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], text: str, message: str
) -> None:
    assert _import(tmp_path, "XYZ.csv", text) == 1
    err = capsys.readouterr().err
    assert f"{tmp_path / 'XYZ.csv'}, {message}" in err
    assert not (tmp_path / "data").exists()  # nothing is stored


# What yf.Ticker("XYZ").history() writes, whose prices are adjusted, across a clock change
HISTORY = """Date,Open,High,Low,Close,Volume,Dividends,Stock Splits,Capital Gains
2024-03-07 00:00:00-05:00,10.0,11.0,9.0,10.5,1003200,0.0,0.0,0.0
2024-03-08 00:00:00-05:00,10.5,11.0,10.0,10.8,480500,0.25,0.0,0.0
2024-03-11 00:00:00-04:00,10.8,11.2,10.6,11.0,201300,0.0,2.0,0.0
"""
# Prices as traded with their adjusted close, half of it before a dividend and a split
ADJUSTED = """date,OPEN,High,low,Close,Adj Close,Volume
2024-03-07,20,22,18,21,10.5,100
2024-03-08,10.5,11,10,10.8,10.8,100
2024-03-11,10.8,11.2,10.6,11,11,100
"""


@pytest.mark.parametrize("text", [HISTORY, ADJUSTED, ADJUSTED.replace("Adj Close", "adj_close")])
def test_files_of_yfinance_and_files_with_an_adjusted_close_import_as_they_are(
    tmp_path: Path, text: str
) -> None:
    assert _import(tmp_path, "XYZ.csv", text) == 0
    prices = load_prices(connect(raw_dir(tmp_path / "data")), ["XYZ"])
    dates = pd.DatetimeIndex(prices.close.index)
    assert dates.strftime("%Y-%m-%d").tolist() == ["2024-03-07", "2024-03-08", "2024-03-11"]
    assert prices.high is not None and prices.low is not None
    columns = [f["XYZ"].tolist() for f in (prices.open, prices.high, prices.low, prices.close)]
    assert columns == [
        [10.0, 10.5, 10.8],
        [11.0, 11.0, 11.2],
        [9.0, 10.0, 10.6],
        [10.5, 10.8, 11.0],
    ]


@pytest.mark.parametrize(
    ("split", "close"),
    [("2", "10.9"), ("0.1", "10.2"), ("1.05", "9.9"), ("2", "7.5"), ("0", "5.2")],
)
def test_a_split_the_prices_allow_for_or_too_small_to_tell_imports(
    tmp_path: Path, split: str, close: str
) -> None:
    text = f"""date,open,high,low,close,stock splits
2024-01-02,10,11,9,10.5,0
2024-01-03,{close},11,5,{close},{split}
"""
    assert _import(tmp_path, "XYZ.csv", text) == 0


@pytest.mark.parametrize(
    ("text", "bar"),
    [
        (HISTORY, ",,,,1200000,0.0,0.0,0.0"),  # what history() writes while the day is open
        (ADJUSTED, "11,11.3,10.9,,,1200000"),  # and with auto_adjust=False
    ],
)
def test_a_last_row_without_a_close_is_left_out_with_a_warning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], text: str, bar: str
) -> None:
    row = f"2024-03-12 00:00:00-04:00,{bar}"
    assert _import(tmp_path, "XYZ.csv", f"{text}{row}\n\n") == 0
    assert capsys.readouterr().out.splitlines()[1:] == [
        "WARNING missing_price XYZ 2024-03-12: the last row has no close and is left out"
    ]
    close = load_prices(connect(raw_dir(tmp_path / "data")), ["XYZ"]).close["XYZ"]
    assert close.tolist() == [10.5, 10.8, 11.0]


def _dated(dates: pd.DatetimeIndex) -> str:
    bars = _bars(synthetic_market(n=len(dates), seed=4).prices)
    return bars.assign(date=dates.strftime("%Y-%m-%d")).to_csv(index=False)


def test_a_csv_with_a_bar_on_every_day_of_the_week_warns_of_its_yearly_figures(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    text = _dated(pd.date_range("2020-01-01", periods=1000))
    assert _import(tmp_path, "BTC-USD.csv", text) == 0
    assert capsys.readouterr().out.splitlines()[1:] == [
        "WARNING rows_per_year BTC-USD: about 365 rows a year, but yearly figures count 252: "
        "returns, volatility and Sharpe ratios come out too small, and lengths in years too long"
    ]


@pytest.mark.parametrize("stored", [True, False], ids=["btc_stored", "together"])
def test_a_ticker_with_a_bar_every_day_sets_no_trading_days_for_the_others(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], stored: bool
) -> None:
    days = pd.date_range("2024-01-01", "2024-12-31")
    weekdays = days[(days.day_of_week < 5) & (days != "2024-12-25")]
    (tmp_path / "BTC.csv").write_text(_dated(days.delete([100, 101, 102, 103])), encoding="utf-8")
    (tmp_path / "XYZ.csv").write_text(_dated(weekdays), encoding="utf-8")
    files = [str(tmp_path / "BTC.csv"), str(tmp_path / "XYZ.csv")]
    for given in [files[:1], files[1:]] if stored else [files]:
        assert update.main(["--data-dir", str(tmp_path / "data"), "--csv", *given]) == 0
    gaps = _gaps(capsys.readouterr().out)
    assert gaps and all("gap BTC 2024-04-" in line for line in gaps)


@pytest.mark.parametrize(("freq", "days"), [("W-FRI", 7), ("MS", 31)])
def test_weekly_and_monthly_bars_are_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], freq: str, days: int
) -> None:
    text = _dated(pd.date_range("2000-01-01", periods=300, freq=freq))
    assert _import(tmp_path, "XYZ.csv", text) == 1
    assert capsys.readouterr().err == (
        f"{tmp_path / 'XYZ.csv'}: expected one row per trading day, got rows that are mostly "
        f"{days} days apart, as weekly or monthly bars are\n"
    )
    assert not (tmp_path / "data").exists()


def test_csv_prices_pass_the_quality_checks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _import(tmp_path, "XYZ.csv", GOOD) == 0
    report = json.loads((tmp_path / "data" / "reports" / "quality.json").read_text("utf-8"))
    assert report["ok"] is True
    capsys.readouterr()
    high_below_close = GOOD + "2024-01-04,10.8,11,10,11.5\n"
    assert _import(tmp_path / "new", "XYZ.csv", high_below_close) == 1
    assert capsys.readouterr().out.splitlines() == [
        "errors: 1, warnings: 0, nothing stored",
        "ERROR ohlc XYZ 2024-01-04: open/close outside low-high",
    ]
    assert not (tmp_path / "new" / "data").exists()


@pytest.mark.parametrize(
    "text",
    [
        GOOD + "2024-01-04,10.8,11,0,10.9\n",
        "date,open,high,low,close\n",
    ],
    ids=["zero_price", "header_only"],
)
def test_a_csv_that_fails_a_check_is_not_stored(tmp_path: Path, text: str) -> None:
    assert _import(tmp_path, "XYZ.csv", text) == 1
    assert not (tmp_path / "data").exists()


@pytest.mark.parametrize(
    "bad", [GOOD + "2024-01-04,10.8,11,0,10.9\n", GOOD + "2024-01-04\n"], ids=["check", "format"]
)
def test_an_import_with_a_bad_file_stores_none(tmp_path: Path, bad: str) -> None:
    (tmp_path / "ABC.csv").write_text(GOOD, encoding="utf-8")
    (tmp_path / "XYZ.csv").write_text(bad, encoding="utf-8")
    files = [str(tmp_path / "ABC.csv"), str(tmp_path / "XYZ.csv")]
    assert update.main(["--data-dir", str(tmp_path / "data"), "--csv", *files]) == 1
    assert not (tmp_path / "data").exists()


def test_a_missing_csv_is_named(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "XYZ.csv"
    assert update.main(["--data-dir", str(tmp_path / "data"), "--csv", str(path)]) == 1
    assert capsys.readouterr().err.startswith(f"{path}: ")
    assert not (tmp_path / "data").exists()


def test_a_csv_with_a_byte_order_mark_is_read_as_without(tmp_path: Path) -> None:
    (tmp_path / "ABC.csv").write_text(GOOD, encoding="utf-8")
    (tmp_path / "XYZ.csv").write_text(GOOD, encoding="utf-8-sig")
    assert (tmp_path / "XYZ.csv").read_bytes().startswith(b"\xef\xbb\xbf")
    files = [str(tmp_path / "ABC.csv"), str(tmp_path / "XYZ.csv")]
    assert update.main(["--data-dir", str(tmp_path / "data"), "--csv", *files]) == 0
    stored = load_prices(connect(raw_dir(tmp_path / "data")), ["ABC", "XYZ"])
    pd.testing.assert_series_equal(stored.close["ABC"], stored.close["XYZ"], check_names=False)
    pd.testing.assert_series_equal(stored.open["ABC"], stored.open["XYZ"], check_names=False)


def test_a_csv_import_prints_its_warnings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # A 2:1 split the file does not adjust for halves the prices from its day on.
    bars = _bars(synthetic_market(n=300, seed=4).prices)
    split = bars["date"].iloc[150]
    before = bars["date"] < split
    bars.loc[before, ["open", "high", "low", "close"]] *= 2
    assert _import(tmp_path, "XYZ.csv", bars.to_csv(index=False)) == 0
    assert capsys.readouterr().out.splitlines()[1:] == [
        f"WARNING jump XYZ {split}: log return -0.685, possibly a 2:1 split without adjustment"
    ]


@pytest.mark.parametrize("ticker", ["SPY", "XYZ"])
def test_a_csv_named_for_a_fetched_ticker_is_stored_with_a_warning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], ticker: str
) -> None:
    assert _import(tmp_path, f"{ticker}.csv", GOOD) == 0
    warned = ["WARNING universe SPY: data.update replaces these prices with Yahoo's"]
    assert capsys.readouterr().out.splitlines()[1:] == (warned if ticker == "SPY" else [])
    assert load_prices(connect(raw_dir(tmp_path / "data")), [ticker]).close.size == 2


def test_an_import_whose_write_fails_stores_none(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = tmp_path / "data"
    blocked = raw_dir(data) / "prices" / "BBB.parquet.tmp"
    blocked.mkdir(parents=True)  # BBB's file cannot be written
    before = sorted(data.rglob("*"))
    files = []
    for ticker in ("AAA", "BBB", "CCC"):
        files.append(str(tmp_path / f"{ticker}.csv"))
        (tmp_path / f"{ticker}.csv").write_text(GOOD, encoding="utf-8")
    assert update.main(["--data-dir", str(data), "--csv", *files]) == 1
    assert "BBB.parquet.tmp" in capsys.readouterr().err
    assert sorted(data.rglob("*")) == before


def test_a_csv_that_ends_before_the_others_is_imported_with_a_warning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # A delisted stock, or a file exported earlier: the range is the user's own.
    bars = _bars(synthetic_market(n=30, seed=4).prices)
    (tmp_path / "AAA.csv").write_text(bars.to_csv(index=False), encoding="utf-8")
    (tmp_path / "OLD.csv").write_text(bars.iloc[:-10].to_csv(index=False), encoding="utf-8")
    files = [str(tmp_path / "AAA.csv"), str(tmp_path / "OLD.csv")]
    assert update.main(["--data-dir", str(tmp_path / "data"), "--csv", *files]) == 0
    last, latest = bars["date"].iloc[-11], bars["date"].iloc[-1]
    line = f"WARNING stale OLD {last}: last bar before the latest date {latest}"
    assert line in capsys.readouterr().out.splitlines()
    stored = load_prices(connect(raw_dir(tmp_path / "data")), ["AAA", "OLD"])
    assert stored.close["OLD"].last_valid_index() == pd.Timestamp(last)


def _gaps(out: str) -> list[str]:
    return [line for line in out.splitlines() if line.startswith("WARNING gap")]


@pytest.mark.parametrize(
    ("stored", "days"),
    [(True, 1), (True, 2), (True, 5), (False, 3), (False, 5)],
    ids=["spy_stored-1", "spy_stored-2", "spy_stored-5", "nothing_stored-3", "nothing_stored-5"],
)
def test_a_csv_missing_trading_days_is_imported_with_a_gap_warning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], stored: bool, days: int
) -> None:
    bars = _bars(synthetic_market(n=300, seed=4).prices)
    if stored:
        assert _import(tmp_path, "SPY.csv", bars.to_csv(index=False)) == 0
        capsys.readouterr()
    missing = bars["date"].iloc[150 : 150 + days]
    assert _import(tmp_path, "GAP.csv", bars.drop(index=missing.index).to_csv(index=False)) == 0
    assert _gaps(capsys.readouterr().out) == [
        f"WARNING gap GAP {day}: no bar on a trading day" for day in missing
    ]
    stored_bars = load_prices(connect(raw_dir(tmp_path / "data")), ["GAP"]).close.notna()
    assert stored_bars.sum().sum() == 300 - days


def test_a_complete_csv_has_no_gap_warning_on_the_holidays_another_file_misses(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # A market closed on the US federal holidays, and a file without its bars from
    # November 2023 to January 2024, a run of weekdays that holds five of them.
    holidays = USFederalHolidayCalendar().holidays("2023-01-01", "2024-12-31")
    days = pd.bdate_range("2023-01-03", "2024-12-31", freq="C", holidays=holidays.tolist())
    bars = _bars(synthetic_market(n=len(days), seed=4).prices)
    bars["date"] = days.strftime("%Y-%m-%d")
    missing = bars[bars["date"] >= "2023-11-01"].iloc[:63]
    (tmp_path / "ALL.csv").write_text(bars.to_csv(index=False), encoding="utf-8")
    (tmp_path / "H63.csv").write_text(
        bars.drop(index=missing.index).to_csv(index=False), encoding="utf-8"
    )
    files = [str(tmp_path / "ALL.csv"), str(tmp_path / "H63.csv")]
    assert update.main(["--data-dir", str(tmp_path / "data"), "--csv", *files]) == 0
    run = pd.bdate_range(missing["date"].iloc[0], missing["date"].iloc[-1])
    assert len(run) == 68
    assert _gaps(capsys.readouterr().out) == [
        f"WARNING gap H63 {day:%Y-%m-%d}: no bar on a trading day" for day in run
    ]


@pytest.mark.parametrize("stored", [True, False], ids=["spy_stored", "nothing_stored"])
def test_a_complete_csv_has_no_gap_warning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], stored: bool
) -> None:
    bars = _bars(synthetic_market(n=300, seed=4).prices)
    if stored:
        assert _import(tmp_path, "SPY.csv", bars.to_csv(index=False)) == 0
    assert _import(tmp_path, "XYZ.csv", bars.to_csv(index=False)) == 0
    assert _gaps(capsys.readouterr().out) == []


def test_two_weekdays_without_a_bar_are_no_gap_without_stored_prices(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Such as the two days markets closed for Hurricane Sandy in 2012.
    bars = _bars(synthetic_market(n=300, seed=4).prices)
    assert (
        _import(tmp_path, "XYZ.csv", bars.drop(index=bars.index[150:152]).to_csv(index=False)) == 0
    )
    assert _gaps(capsys.readouterr().out) == []
