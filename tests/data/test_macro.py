import io
import urllib.error
import urllib.parse
import urllib.request
from email.message import Message
from pathlib import Path

import pandas as pd
import pytest

from backtest_lab.data import macro
from backtest_lab.data.fetch import FetchError
from backtest_lab.data.macro import Frequency, cash_rate, parse
from backtest_lab.data.prices import exchange_today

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
    df = parse(DAILY_CSV, "DGS10", Frequency.DAILY)
    assert list(df["date"].dt.strftime("%Y-%m-%d")) == ["2024-03-28", "2024-04-01"]
    assert list(df["available_date"].dt.strftime("%Y-%m-%d")) == ["2024-03-29", "2024-04-02"]
    assert list(df["value"]) == [4.20, 4.33]
    assert (df["series"] == "DGS10").all()


def test_daily_values_skip_fed_holidays() -> None:
    csv = "observation_date,DGS10\n2024-11-08,4.31\n2024-10-11,4.10\n"
    df = parse(csv, "DGS10", Frequency.DAILY)
    # 2024-11-11 (Veterans Day) and 2024-10-14 (Columbus Day): Fed closed, stocks open
    assert list(df["available_date"].dt.strftime("%Y-%m-%d")) == ["2024-11-12", "2024-10-15"]


def test_monthly_values_are_available_at_end_of_next_month() -> None:
    df = parse(MONTHLY_CSV, "UNRATE", Frequency.MONTHLY)
    assert list(df["date"].dt.strftime("%Y-%m-%d")) == ["2024-01-01", "2024-12-01"]
    assert list(df["available_date"].dt.strftime("%Y-%m-%d")) == ["2024-02-29", "2025-01-31"]


def test_late_release_uses_actual_release_date() -> None:
    csv = "observation_date,UNRATE\n2025-08-01,4.3\n2025-09-01,4.4\n"
    df = parse(csv, "UNRATE", Frequency.MONTHLY)
    assert list(df["available_date"].dt.strftime("%Y-%m-%d")) == ["2025-09-30", "2025-11-20"]


def test_dates_match_price_date_type() -> None:
    df = parse(DAILY_CSV, "DGS10", Frequency.DAILY)
    assert df["date"].dtype == pd.DatetimeIndex([], dtype="datetime64[us]").dtype


def test_rejects_unexpected_layout() -> None:
    with pytest.raises(ValueError, match="unexpected columns"):
        parse("<html>error</html>", "DGS10", Frequency.DAILY)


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
    obs = parse(CASH_CSV, "DGS3MO", Frequency.DAILY)
    rate = cash_rate("DGS3MO", obs, pd.bdate_range("2024-10-10", "2024-10-23").as_unit("us"))
    # Each value is published the next Fed business day, so the one for 10-11 on 10-15,
    # and the newest one published carries forward until the next.
    yields = [4.60, 4.62, 4.62, 4.61, 4.63, 4.65, 4.65, 4.65, 4.65, 4.65]
    assert rate.name == "DGS3MO"
    assert rate.to_list() == [y / 100 / 252 for y in yields]


def test_the_cash_rate_refuses_dates_the_cache_does_not_cover() -> None:
    obs = parse(CASH_CSV, "DGS3MO", Frequency.DAILY)
    # Nothing is published by 2024-10-09, and no later value is filled backward.
    with pytest.raises(ValueError, match="no DGS3MO value from the 7 days before 2024-10-09"):
        cash_rate("DGS3MO", obs, pd.bdate_range("2024-10-09", "2024-10-23").as_unit("us"))
    # The newest value, of 2024-10-16, is more than 7 days old on 2024-10-24 (D011).
    with pytest.raises(ValueError, match="before 2024-10-24"):
        cash_rate("DGS3MO", obs, pd.bdate_range("2024-10-10", "2024-10-25").as_unit("us"))


class FakeFred:
    """Stands in for urlopen: raises `errors` in turn, then serves DFF_CSV."""

    def __init__(self, *errors: Exception) -> None:
        self.errors = list(errors)
        self.requests: list[urllib.request.Request] = []

    def __call__(self, request: urllib.request.Request, timeout: float) -> io.BytesIO:
        self.requests.append(request)
        if self.errors:
            raise self.errors.pop(0)
        return io.BytesIO(DFF_CSV.encode())


DFF_CSV = DAILY_CSV.replace("DGS10", "DFF")


def _http_error(code: int, reason: str) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://example.test", code, reason, Message(), None)


def test_download_retries_an_error_then_parses(monkeypatch: pytest.MonkeyPatch) -> None:
    fred = FakeFred(_http_error(503, "Service Unavailable"), urllib.error.URLError("timed out"))
    monkeypatch.setattr(urllib.request, "urlopen", fred)
    delays: list[float] = []
    df = macro.download("DFF", sleep=delays.append)
    assert [r.get_header("User-agent") for r in fred.requests] == [macro.USER_AGENT] * 3
    assert list(df["value"]) == [4.20, 4.33]
    assert delays == [2.0, 4.0]


@pytest.mark.parametrize(
    ("series_id", "host"), [("DFF", "fred.stlouisfed.org"), ("DGS3MO", "home.treasury.gov")]
)
def test_a_refusal_fails_at_once_naming_the_series_and_source(
    monkeypatch: pytest.MonkeyPatch, series_id: str, host: str
) -> None:
    # FRED refuses every request its cache does not hold, so a retry cannot help (D059).
    fake = FakeFred(_http_error(403, "Forbidden"))
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    delays: list[float] = []
    with pytest.raises(FetchError) as info:
        macro.download(series_id, sleep=delays.append)
    assert info.value.source == series_id
    assert info.value.reason == f"HTTP 403 Forbidden from {host}"
    assert urllib.parse.urlsplit(fake.requests[0].full_url).hostname == host
    assert len(fake.requests) == 1
    assert delays == []


TREASURY = Path(__file__).parent / "treasury"


class FakeTreasury:
    """Stands in for urlopen with the par yield curve files in tests/data/treasury, from
    2024-12-16 to 2025-01-10. Other past years have no rows, and the current year has no
    file before its first yields are published (HTTP 404)."""

    def __init__(self) -> None:
        self.years: list[int] = []

    def __call__(self, request: urllib.request.Request, timeout: float) -> io.BytesIO:
        url = request.full_url
        assert url.startswith("https://home.treasury.gov/")
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
        year = int(query["field_tdr_date_value"][0])
        self.years.append(year)
        if year == exchange_today().year:
            raise urllib.error.HTTPError(url, 404, "Not Found", Message(), None)
        path = TREASURY / f"{year}.csv"
        return io.BytesIO(path.read_bytes() if path.exists() else b'Date,"3 Mo","10 Yr"\n')


@pytest.mark.parametrize("series_id", ["DGS3MO", "DGS10"])
def test_the_treasury_yields_equal_fred(monkeypatch: pytest.MonkeyPatch, series_id: str) -> None:
    treasury = FakeTreasury()
    monkeypatch.setattr(urllib.request, "urlopen", treasury)
    delays: list[float] = []
    df = macro.download(series_id, sleep=delays.append)
    assert treasury.years == list(range(1990, exchange_today().year + 1))
    assert delays == []
    # The same dates, values and publication dates as FRED's, over Christmas, New Year's
    # Day and the turn of the year.
    fred = (TREASURY / f"fred-{series_id}.csv").read_text(encoding="utf-8").split("\n", 2)[2]
    pd.testing.assert_frame_equal(df, parse(fred, series_id, Frequency.DAILY))
    assert df["available_date"].iloc[[6, 10]].dt.strftime("%Y-%m-%d").to_list() == [
        "2024-12-26",
        "2025-01-02",
    ]


@pytest.mark.network
def test_download_dff() -> None:
    from backtest_lab.data.macro import download

    df = download("DFF")
    assert df["date"].min() == pd.Timestamp("1954-07-01")


@pytest.mark.network
def test_treasury_year() -> None:
    df = macro.treasury_year("DGS3MO", 2024)
    assert len(df) == 250
    first_last = df["date"].iloc[[0, -1]].dt.strftime("%Y-%m-%d").to_list()
    assert first_last == ["2024-01-02", "2024-12-31"]
    assert df["value"].iloc[[0, -1]].to_list() == [5.46, 4.37]
