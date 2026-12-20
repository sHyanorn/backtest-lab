import io
import json
import urllib.error
import urllib.parse
import urllib.request
from datetime import date
from email.message import Message
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from backtest_lab.data import macro, update
from backtest_lab.data.fetch import FetchError
from backtest_lab.data.macro import cash_rate, observations
from backtest_lab.data.prices import exchange_today
from backtest_lab.data.store import macro_file, write_parquet_atomic

FIXTURES = Path(__file__).parent / "macro"


def fred(text: str, series_id: str) -> pd.DataFrame:
    """Observations from rows laid out as FRED's CSV: observation_date and the series,
    with '.' or nothing where it has no value, after any lines that start with #."""
    raw = pd.read_csv(io.StringIO(text), na_values=["."], comment="#").dropna()
    assert list(raw.columns) == ["observation_date", series_id]
    dates = pd.DatetimeIndex(pd.to_datetime(raw["observation_date"])).as_unit("us")
    return observations(series_id, dates, raw[series_id])


@pytest.fixture(autouse=True)
def _no_cached_bls_queries() -> None:
    macro.forget_bls_queries()


DAILY_CSV = """observation_date,DGS10
2024-03-28,4.20
2024-03-29,.
2024-04-01,4.33
"""

MONTHLY_CSV = """observation_date,UNRATE
2024-01-01,3.7
2024-02-01,
2024-12-01,4.1
"""


def test_daily_values_are_available_next_business_day() -> None:
    df = fred(DAILY_CSV, "DGS10")
    assert list(df["date"].dt.strftime("%Y-%m-%d")) == ["2024-03-28", "2024-04-01"]
    assert list(df["available_date"].dt.strftime("%Y-%m-%d")) == ["2024-03-29", "2024-04-02"]
    assert list(df["value"]) == [4.20, 4.33]
    assert (df["series"] == "DGS10").all()


def test_daily_values_skip_fed_holidays() -> None:
    csv = "observation_date,DGS10\n2024-11-08,4.31\n2024-10-11,4.10\n"
    df = fred(csv, "DGS10")
    # 2024-11-11 (Veterans Day) and 2024-10-14 (Columbus Day): Fed closed, stocks open
    assert list(df["available_date"].dt.strftime("%Y-%m-%d")) == ["2024-11-12", "2024-10-15"]


def test_monthly_values_are_available_at_end_of_next_month() -> None:
    df = fred(MONTHLY_CSV, "UNRATE")
    assert list(df["date"].dt.strftime("%Y-%m-%d")) == ["2024-01-01", "2024-12-01"]
    assert list(df["available_date"].dt.strftime("%Y-%m-%d")) == ["2024-02-29", "2025-01-31"]


def test_late_release_uses_actual_release_date() -> None:
    csv = "observation_date,UNRATE\n2025-08-01,4.3\n2025-09-01,4.4\n"
    df = fred(csv, "UNRATE")
    assert list(df["available_date"].dt.strftime("%Y-%m-%d")) == ["2025-09-30", "2025-11-20"]


def test_dates_match_price_date_type() -> None:
    df = macro.parse_h15((FIXTURES / "h15-treasury.csv").read_text(encoding="utf-8"), "DGS10")
    assert df["date"].dtype == pd.DatetimeIndex([], dtype="datetime64[us]").dtype


def test_rejects_unexpected_layout() -> None:
    with pytest.raises(ValueError, match="unexpected columns"):
        macro.parse_h15("<html>\n" * 8, "DGS10")


# Columbus Day, 2024-10-14, has no value and the Fed is closed.
CASH_CSV = """observation_date,DGS3MO
2024-10-09,4.60
2024-10-10,4.62
2024-10-11,4.61
2024-10-14,.
2024-10-15,4.63
2024-10-16,4.65
"""


def test_the_cash_rate_is_the_yield_published_by_each_close() -> None:
    obs = fred(CASH_CSV, "DGS3MO")
    rate = cash_rate("DGS3MO", obs, pd.bdate_range("2024-10-10", "2024-10-23").as_unit("us"))
    # Each value is published the next Fed business day, so the one for 10-11 on 10-15,
    # and the newest one published carries forward until the next.
    yields = [4.60, 4.62, 4.62, 4.61, 4.63, 4.65, 4.65, 4.65, 4.65, 4.65]
    assert rate.name == "DGS3MO"
    assert rate.to_list() == [y / 100 / 252 for y in yields]


def test_the_cash_rate_refuses_dates_the_cache_does_not_cover() -> None:
    obs = fred(CASH_CSV, "DGS3MO")
    # Nothing is published by 2024-10-09, and no later value is filled backward.
    with pytest.raises(ValueError, match="no DGS3MO value from the 7 days before 2024-10-09"):
        cash_rate("DGS3MO", obs, pd.bdate_range("2024-10-09", "2024-10-23").as_unit("us"))
    # The newest value, of 2024-10-16, is more than 7 days old on 2024-10-24 (D011).
    with pytest.raises(ValueError, match="before 2024-10-24"):
        cash_rate("DGS3MO", obs, pd.bdate_range("2024-10-10", "2024-10-25").as_unit("us"))


def _http_error(code: int, reason: str) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://example.test", code, reason, Message(), None)


class FakeSources:
    """Stands in for urlopen: raises `errors` in turn, then serves the H.15 files in
    tests/data/macro, from 2024-12-16 to 2025-01-10, and BLS answers to queries of both
    series, which have rows from October 1969 to March 1970 and in other queries one month
    never published; `answers` names the file that answers the query starting in a given
    year."""

    def __init__(self, *errors: Exception, answers: dict[str, str] | None = None) -> None:
        self.errors = list(errors)
        self.answers = answers or {}
        self.requests: list[urllib.request.Request] = []
        self.queries: list[dict[str, Any]] = []

    def __call__(self, request: urllib.request.Request, timeout: float) -> io.BytesIO:
        self.requests.append(request)
        if self.errors:
            raise self.errors.pop(0)
        url = request.full_url
        if url.startswith("https://www.federalreserve.gov/datadownload/"):
            package = "fedfunds" if "c5025f4bbbed155a6f17c587772ed69e" in url else "treasury"
            return io.BytesIO((FIXTURES / f"h15-{package}.csv").read_bytes())
        assert url == macro.BLS_URL
        assert isinstance(request.data, bytes)
        query = json.loads(request.data)
        self.queries.append(query)
        if query["startyear"] in self.answers:
            return io.BytesIO((FIXTURES / self.answers[query["startyear"]]).read_bytes())
        if query["startyear"] <= "1969" <= query["endyear"]:
            return io.BytesIO((FIXTURES / "bls-1967-1976.json").read_bytes())
        never = [{"year": query["startyear"], "period": "M01", "value": "-"}]
        series = [{"seriesID": sid, "data": never} for sid in query["seriesid"]]
        reply = {"status": "REQUEST_SUCCEEDED", "message": [], "Results": {"series": series}}
        return io.BytesIO(json.dumps(reply).encode())


def test_download_retries_an_error_then_parses(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeSources(_http_error(503, "Service Unavailable"), urllib.error.URLError("timed out"))
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    delays: list[float] = []
    df = macro.download("DFF", sleep=delays.append)
    assert [r.get_header("User-agent") for r in fake.requests] == [macro.USER_AGENT] * 3
    assert list(df["value"].iloc[:4]) == [4.58, 4.58, 4.58, 4.33]
    assert delays == [2.0, 4.0]


@pytest.mark.parametrize(
    ("series_id", "host"), [("DFF", "www.federalreserve.gov"), ("UNRATE", "api.bls.gov")]
)
def test_a_refusal_fails_at_once_naming_the_series_and_source(
    monkeypatch: pytest.MonkeyPatch, series_id: str, host: str
) -> None:
    # A refused request is refused again for minutes, so a retry cannot help (D062).
    fake = FakeSources(_http_error(403, "Forbidden"))
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    delays: list[float] = []
    with pytest.raises(FetchError) as info:
        macro.download(series_id, sleep=delays.append)
    assert info.value.source == series_id
    assert info.value.reason == f"HTTP 403 Forbidden from {host}"
    assert urllib.parse.urlsplit(fake.requests[0].full_url).hostname == host
    assert len(fake.requests) == 1
    assert delays == []


@pytest.mark.parametrize("series_id", ["DGS3MO", "DGS10", "DFF"])
def test_the_h15_rates_equal_fred(monkeypatch: pytest.MonkeyPatch, series_id: str) -> None:
    monkeypatch.setattr(urllib.request, "urlopen", FakeSources())
    df = macro.download(series_id)
    # The same dates, values and publication dates as FRED's, over Christmas, New Year's
    # Day and the turn of the year; DFF has a value for every day, holidays included.
    rows = (FIXTURES / f"fred-{series_id}.csv").read_text(encoding="utf-8")
    pd.testing.assert_frame_equal(df, fred(rows, series_id))
    assert len(df) == (26 if series_id == "DFF" else 18)


def test_the_bls_series_equal_fred_and_share_their_queries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeSources()
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    for series_id in ("CPIAUCSL", "UNRATE"):
        df = macro.download(series_id)
        # The same months, values and publication dates as FRED's (D010).
        rows = (FIXTURES / f"fred-{series_id}.csv").read_text(encoding="utf-8")
        pd.testing.assert_frame_equal(df, fred(rows, series_id))
    # One query for each 10 years from 1947, each for both series.
    last = exchange_today().year
    assert [(q["startyear"], q["endyear"]) for q in fake.queries] == [
        (str(y), str(min(y + 9, last))) for y in range(1947, last + 1, 10)
    ]
    assert all(q["seriesid"] == ["CUSR0000SA0", "LNS14000000"] for q in fake.queries)


@pytest.mark.parametrize("answer", ["bls-2027-empty.json", "bls-2027-omitted.json"])
def test_a_bls_year_not_yet_published_has_no_rows(
    monkeypatch: pytest.MonkeyPatch, answer: str
) -> None:
    # Until the January figures come out in February, the query for the current year has
    # no data, and BLS may answer with the series empty or leave the series out.
    monkeypatch.setattr(macro, "exchange_today", lambda: date(2027, 1, 15))
    fake = FakeSources(answers={"2027": answer})
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    for series_id in ("CPIAUCSL", "UNRATE"):
        rows = (FIXTURES / f"fred-{series_id}.csv").read_text(encoding="utf-8")
        pd.testing.assert_frame_equal(macro.download(series_id), fred(rows, series_id))
    assert [q["startyear"] for q in fake.queries][-1] == "2027"


def test_a_past_bls_query_without_its_series_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(macro, "exchange_today", lambda: date(2027, 1, 15))
    monkeypatch.setattr(
        urllib.request, "urlopen", FakeSources(answers={"2017": "bls-2027-omitted.json"})
    )
    with pytest.raises(
        ValueError, match=r"api\.bls\.gov sent no rows of LNS14000000 for 2017 to 2026"
    ):
        macro.download("UNRATE")


def test_a_past_bls_query_without_rows_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    # Taken as no rows, it would cut 120 months out of the series (D063).
    fake = FakeSources(answers={"1957": "bls-2027-empty.json"})
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    with pytest.raises(
        ValueError, match=r"api\.bls\.gov sent no rows of CUSR0000SA0 for 1957 to 1966"
    ):
        macro.download("CPIAUCSL")


def test_a_failed_bls_query_is_sent_twice_at_most(monkeypatch: pytest.MonkeyPatch) -> None:
    # Each query counts against the daily limit, so a failure is retried once.
    reply = {"status": "REQUEST_NOT_PROCESSED", "message": ["Invalid request"], "Results": {}}
    requests: list[urllib.request.Request] = []

    def answer(request: urllib.request.Request, timeout: float) -> io.BytesIO:
        requests.append(request)
        return io.BytesIO(json.dumps(reply).encode())

    monkeypatch.setattr(urllib.request, "urlopen", answer)
    delays: list[float] = []
    with pytest.raises(FetchError) as info:
        macro.download("CPIAUCSL", sleep=delays.append)
    assert info.value.reason == (
        "ValueError: api.bls.gov answered REQUEST_NOT_PROCESSED: Invalid request"
    )
    assert len(requests) == 2
    assert delays == [2.0]


def test_a_failed_bls_query_is_sent_twice_in_a_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The second series shares the query, so it fails without sending it again.
    fake = FakeSources()

    def answer(request: urllib.request.Request, timeout: float) -> io.BytesIO:
        if isinstance(request.data, bytes) and json.loads(request.data)["startyear"] == "1957":
            fake.queries.append(json.loads(request.data))
            raise _http_error(500, "Internal Server Error")
        return fake(request, timeout)

    def update_series(series_id: str, root: Path) -> None:
        write_parquet_atomic(
            macro.download(series_id, sleep=lambda s: None), macro_file(root, series_id)
        )

    monkeypatch.setattr(urllib.request, "urlopen", answer)
    report = update.run(
        tmp_path, tickers=(), series=("CPIAUCSL", "UNRATE"), update_macro=update_series
    )
    reason = "HTTPError: HTTP Error 500: Internal Server Error"
    assert report["fetch_failures"] == {"CPIAUCSL": reason, "UNRATE": reason}
    assert [q["startyear"] for q in fake.queries] == ["1947", "1957", "1957"]


def test_a_second_run_in_one_process_sends_its_bls_queries_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # As in a notebook that runs the update again once BLS answers.
    fake = FakeSources()
    failing = {"1957"}

    def answer(request: urllib.request.Request, timeout: float) -> io.BytesIO:
        if isinstance(request.data, bytes) and json.loads(request.data)["startyear"] in failing:
            fake.queries.append(json.loads(request.data))
            raise _http_error(500, "Internal Server Error")
        return fake(request, timeout)

    def update_series(series_id: str, root: Path) -> None:
        write_parquet_atomic(
            macro.download(series_id, sleep=lambda s: None), macro_file(root, series_id)
        )

    monkeypatch.setattr(urllib.request, "urlopen", answer)
    series = ("CPIAUCSL", "UNRATE")
    first = update.run(tmp_path, tickers=(), series=series, update_macro=update_series)
    assert set(first["fetch_failures"]) == set(series)
    fake.queries.clear()
    failing.clear()
    second = update.run(tmp_path, tickers=(), series=series, update_macro=update_series)
    assert second["fetch_failures"] == {}
    assert [q["startyear"] for q in fake.queries] == [str(y) for y, _ in macro._bls_years()]


def test_a_bls_month_never_published_has_no_row() -> None:
    # data.bls.gov shows October 2025, lost to the lapse in appropriations, as '-'.
    rows = [
        {"year": "2025", "period": "M11", "value": "4.5"},
        {"year": "2025", "period": "M10", "value": "-"},
        {"year": "2025", "period": "M09", "value": "4.4"},
    ]
    df = macro.parse_bls(rows, "UNRATE")
    assert list(df["date"].dt.strftime("%Y-%m")) == ["2025-09", "2025-11"]
    assert list(df["available_date"].dt.strftime("%Y-%m-%d")) == ["2025-11-20", "2025-12-31"]


def test_the_bls_daily_limit_fails_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    limit = (FIXTURES / "bls-limit.json").read_bytes()
    requests: list[urllib.request.Request] = []

    def refuse(request: urllib.request.Request, timeout: float) -> io.BytesIO:
        requests.append(request)
        return io.BytesIO(limit)

    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    delays: list[float] = []
    with pytest.raises(FetchError) as info:
        macro.download("CPIAUCSL", sleep=delays.append)
    assert info.value.source == "CPIAUCSL"
    assert info.value.reason == (
        "api.bls.gov allows about 25 queries a day from one address and this address has used"
        f" them; this run needs {len(macro._bls_years())}, one for each 10 years since 1947."
        " Run the update again the next day"
    )
    assert len(requests) == 1
    assert delays == []


@pytest.mark.parametrize(
    ("year", "queries", "last"), [(2026, 8, (2017, 2026)), (2027, 9, (2027, 2027))]
)
def test_a_run_asks_bls_one_query_for_each_10_years(
    monkeypatch: pytest.MonkeyPatch, year: int, queries: int, last: tuple[int, int]
) -> None:
    # About 25 a day from one address, so about two runs a day (README, D063).
    monkeypatch.setattr(macro, "exchange_today", lambda: date(year, 12, 31))
    years = macro._bls_years()
    assert len(years) == queries
    assert years[0] == (1947, 1956)
    assert years[-1] == last


@pytest.mark.network
def test_download_dff() -> None:
    df = macro.download("DFF")
    assert df["date"].min() == pd.Timestamp("1954-07-01")


@pytest.mark.network
def test_a_bls_query() -> None:
    rows = macro._bls(2015, 2024)
    assert {sid: len(r) for sid, r in rows.items()} == {"CUSR0000SA0": 120, "LNS14000000": 120}
