import io
import urllib.error
import urllib.request
from email.message import Message

import pandas as pd
import pytest

from backtest_lab.data import macro
from backtest_lab.data.fetch import FetchError
from backtest_lab.data.macro import Frequency, cash_rate, parse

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
    """Stands in for urlopen: refuses the first `refusals` requests with a 403."""

    def __init__(self, refusals: int) -> None:
        self.refusals = refusals
        self.requests: list[urllib.request.Request] = []

    def __call__(self, request: urllib.request.Request, timeout: float) -> io.BytesIO:
        self.requests.append(request)
        if len(self.requests) <= self.refusals:
            raise urllib.error.HTTPError(request.full_url, 403, "Forbidden", Message(), None)
        return io.BytesIO(DAILY_CSV.encode())


def test_download_retries_a_refusal_then_parses(monkeypatch: pytest.MonkeyPatch) -> None:
    fred = FakeFred(refusals=2)
    monkeypatch.setattr(urllib.request, "urlopen", fred)
    delays: list[float] = []
    df = macro.download("DGS10", sleep=delays.append)
    assert [r.get_header("User-agent") for r in fred.requests] == [macro.USER_AGENT] * 3
    assert list(df["value"]) == [4.20, 4.33]
    assert delays == [15.0, 30.0]


def test_download_gives_up_naming_the_series(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(urllib.request, "urlopen", FakeFred(refusals=5))
    delays: list[float] = []
    with pytest.raises(FetchError) as info:
        macro.download("DGS10", sleep=delays.append)
    assert info.value.source == "DGS10"
    assert info.value.reason == "HTTPError: HTTP Error 403: Forbidden"
    assert delays == [15.0, 30.0, 60.0, 120.0]


@pytest.mark.network
def test_download_dgs10() -> None:
    from backtest_lab.data.macro import download

    df = download("DGS10")
    assert df["date"].min() == pd.Timestamp("1962-01-02")
