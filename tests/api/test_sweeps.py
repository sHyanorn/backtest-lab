import json
import multiprocessing
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backtest_lab.api import jobs, main
from backtest_lab.api.jobs import STOPPED, TRIALS_DIR, JobStore
from backtest_lab.api.main import create_app
from backtest_lab.api.schemas import SweepRequest
from backtest_lab.data.store import connect, load_prices, macro_series, write_parquet_atomic
from backtest_lab.engine.backtest import Costs, Prices
from backtest_lab.strategies import MarketData
from backtest_lab.validation.ledger import (
    Configuration,
    OtherSweeps,
    Sweep,
    configurations,
    same_data,
)
from backtest_lab.validation.report import Settings, build_report
from backtest_lab.validation.search import Grid, Trials, run_grid
from tests.api.conftest import N_DAYS, local_client, write_cache
from tests.factories import price_frame

SWEEP = {
    "strategy": "ma_crossover",
    "axes": {"fast": [5, 10], "slow": [50, 100]},
    "fixed": {"ticker": "SPY"},
}

# Long enough to still be running when a test stops the server.
LONG_SWEEP = {
    "strategy": "random_signal",
    "axes": {"seed": list(range(500))},
    "fixed": {"ticker": "SPY"},
    "categorical": ["seed"],
}

# The grid the API builds from SWEEP: every other parameter fixed at its default.
GRID = Grid.of(SWEEP["axes"], {"ticker": "SPY", "allow_short": False})  # type: ignore[arg-type]


def wait(client: TestClient, job_id: str, timeout: float = 120.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        body: dict[str, Any] = client.get(f"/api/sweeps/{job_id}").json()
        if body["status"] in ("done", "failed"):
            return body
        time.sleep(0.05)
    raise AssertionError("sweep did not finish")


def direct_report(
    data_dir: Path,
    grid: Grid,
    strategy: str,
    benchmark: str,
    earlier: Sequence[str] = (),
    cash_rate: float | Literal["DGS3MO"] = 0.0,
) -> bytes:
    """The report computed without the API, as the demo runner does, counting the stored
    trials of the `earlier` sweeps."""
    con = connect(data_dir / "raw")
    data = MarketData(
        prices=load_prices(con, [benchmark]),
        macro={s: macro_series(con, s) for s in ("DGS10", "DGS3MO")},
    ).with_cash_rate(cash_rate)
    trials = run_grid(strategy, grid, data, processes=1)
    stored = tuple((i, Trials.load(data_dir / "jobs" / i / TRIALS_DIR).returns) for i in earlier)
    report = build_report(trials, data, benchmark, Settings(), OtherSweeps(stored))
    return (report.model_dump_json(indent=2) + "\n").encode()


@pytest.mark.parametrize("processes", [1, 2])
def test_report_is_byte_identical_to_the_direct_pipeline(data_dir: Path, processes: int) -> None:
    with local_client(create_app(data_dir, processes=processes)) as client:
        r = client.post("/api/sweeps", json=SWEEP)
        assert r.status_code == 202, r.text
        status = wait(client, r.json()["id"])
        assert status["status"] == "done", status
        assert status["done"] == status["n_trials"] == 4
        report = client.get(f"/api/sweeps/{status['id']}/report")
    assert report.content == direct_report(data_dir, GRID, "ma_crossover", "SPY")
    body = report.json()
    assert status["selected_trial"] == body["selected"]["trial"]
    assert status["selected_params"] == body["selected"]["params"]
    assert status["verdict"] == body["overall"]["verdict"]


def test_a_report_counts_the_trials_of_earlier_sweeps_on_the_same_data(tmp_path: Path) -> None:
    write_cache(tmp_path)
    axes = {"fast": [8, 15, 20], "slow": [60, 80]}
    with local_client(create_app(tmp_path, processes=1)) as client:
        first = wait(client, client.post("/api/sweeps", json=SWEEP).json()["id"])
        second = wait(client, client.post("/api/sweeps", json=SWEEP | {"axes": axes}).json()["id"])
        assert (first["status"], second["status"]) == ("done", "done")
        report = client.get(f"/api/sweeps/{second['id']}/report")
    dsr = report.json()["checks"]["deflated_sharpe"]
    assert dsr["metrics"]["n_trials"] == 4 + 6
    grid = Grid.of(axes, {"ticker": "SPY", "allow_short": False})
    alone = json.loads(direct_report(tmp_path, grid, "ma_crossover", "SPY"))
    assert alone["checks"]["deflated_sharpe"]["metrics"]["n_trials"] == 6
    assert dsr["metrics"]["dsr"] < alone["checks"]["deflated_sharpe"]["metrics"]["dsr"]
    assert (
        f"are this sweep's 6 and 4 from 1 other sweep on the same data (sweep {first['id']}: 4)"
        in (dsr["summary"])
    )
    assert report.content == direct_report(tmp_path, grid, "ma_crossover", "SPY", [first["id"]])


def test_a_report_names_the_earlier_sweeps_whose_results_were_deleted(tmp_path: Path) -> None:
    write_cache(tmp_path)
    axes = {"fast": [8, 15, 20], "slow": [60, 80]}
    with local_client(create_app(tmp_path, processes=1)) as client:
        first = wait(client, client.post("/api/sweeps", json=SWEEP).json()["id"])
        other = wait(
            client,
            client.post("/api/sweeps", json=SWEEP | {"fixed": {"ticker": "IEF"}}).json()["id"],
        )
        # The cleanup D018 describes: the directory goes, the row stays.
        shutil.rmtree(tmp_path / "jobs" / first["id"])
        shutil.rmtree(tmp_path / "jobs" / other["id"])
        second = wait(client, client.post("/api/sweeps", json=SWEEP | {"axes": axes}).json()["id"])
        assert second["status"] == "done", second
        dsr = client.get(f"/api/sweeps/{second['id']}/report").json()["checks"]["deflated_sharpe"]
        assert dsr["metrics"]["n_trials"] == 6
        assert dsr["summary"].endswith(
            " The 6 settings are this sweep's alone. The count may leave out up to 4 settings of "
            f"1 other sweep whose results were deleted (sweep {first['id']}: 4)."
        )
        gone = client.get(f"/api/sweeps/{first['id']}/report")
        assert (gone.status_code, gone.json()["detail"]) == (
            404,
            "the results of this sweep were deleted",
        )


def test_a_report_does_not_count_sweeps_on_other_data(tmp_path: Path) -> None:
    write_cache(tmp_path, n=3400)
    day = pd.bdate_range("2010-01-04", periods=3400).date.astype(str)
    with local_client(create_app(tmp_path, processes=1)) as client:

        def run(sweep: dict[str, Any]) -> str:
            status = wait(client, client.post("/api/sweeps", json=sweep).json()["id"])
            assert status["status"] == "done", status
            return str(status["id"])

        other = SWEEP | {"axes": {"fast": [8, 15], "slow": [60, 80]}}
        before = run(other | {"end": day[1650]})  # ends before the last sweep's dates start
        run(SWEEP | {"fixed": {"ticker": "IEF"}})
        short = run(other | {"start": day[900], "end": day[2600]})  # too few days in common
        # Results deleted on dates the last sweep does not share are not missed.
        shutil.rmtree(tmp_path / "jobs" / before)
        last = run(SWEEP | {"start": day[1700]})
        dsr = client.get(f"/api/sweeps/{last}/report").json()["checks"]["deflated_sharpe"]
    assert dsr["metrics"]["n_trials"] == 4
    assert dsr["summary"].endswith(
        " The 4 settings are this sweep's alone. It does not count 1 other sweep that shares "
        f"fewer than the 1,512 days a report needs (sweep {short}: 4 settings, 801 days)."
    )


def test_each_configuration_counts_once_across_sweeps(tmp_path: Path) -> None:
    write_cache(tmp_path, n=3400)
    day = pd.bdate_range("2010-01-04", periods=3400).date.astype(str)
    superset = SWEEP | {"axes": {"fast": [5, 10, 20], "slow": [50, 100]}}
    reordered = SWEEP | {"axes": {"slow": [50, 100], "fast": [5, 10]}}
    sweeps = [
        SWEEP,
        SWEEP | {"start": day[300]},  # the same configurations on fewer days
        superset,  # adds the two with fast 20
        SWEEP | {"benchmark": "IEF"},
        SWEEP | {"benchmark": "SPY"},  # the default, given
        reordered,  # equal in value, different as text
    ]
    with local_client(create_app(tmp_path, processes=1)) as client:
        counts = []
        for sweep in sweeps:
            status = wait(client, client.post("/api/sweeps", json=sweep).json()["id"])
            assert status["status"] == "done", status
            report = client.get(f"/api/sweeps/{status['id']}/report").json()
            counts.append(report["checks"]["deflated_sharpe"]["metrics"]["n_trials"])
    assert counts == [4, 4, 6, 6, 6, 6]


def test_a_sweep_earns_and_records_the_cash_rate(client: TestClient, data_dir: Path) -> None:
    status = wait(
        client, client.post("/api/sweeps", json=SWEEP | {"cash_rate": "DGS3MO"}).json()["id"]
    )
    assert status["status"] == "done", status
    report = client.get(f"/api/sweeps/{status['id']}/report")
    assert report.json()["cash_rate"] == "DGS3MO"
    assert report.content == direct_report(
        data_dir, GRID, "ma_crossover", "SPY", cash_rate="DGS3MO"
    )
    trials = Trials.load(data_dir / "jobs" / status["id"] / TRIALS_DIR)
    assert trials.cash_rate == "DGS3MO"


def test_sweeps_that_differ_only_in_the_cash_rate_count_as_separate_trials(
    data_dir: Path,
) -> None:
    with local_client(create_app(data_dir, processes=1)) as client:

        def count(sweep: dict[str, Any]) -> int:
            status = wait(client, client.post("/api/sweeps", json=sweep).json()["id"])
            assert status["status"] == "done", status
            report = client.get(f"/api/sweeps/{status['id']}/report").json()
            if sweep is SWEEP:  # as if written before trials recorded the rate
                meta = data_dir / "jobs" / status["id"] / TRIALS_DIR / "trials.json"
                meta.write_text(re.sub(r'\n  "cash_rate": [^\n]*', "", meta.read_text()))
            return int(report["checks"]["deflated_sharpe"]["metrics"]["n_trials"])

        counts = [
            count(SWEEP),
            count(SWEEP | {"cash_rate": "DGS3MO"}),
            count(SWEEP | {"cash_rate": 1e-4}),
            count(SWEEP | {"cash_rate": "DGS3MO"}),  # a repeated request counts once
            count(SWEEP | {"cash_rate": 0}),  # as does the first, which reads as rate 0
        ]
    assert counts == [4, 8, 12, 12, 12]


def test_a_sweep_stored_before_the_borrow_fee_reads_as_paying_none(data_dir: Path) -> None:
    free = SWEEP | {"costs": {"borrow_bps": 0}}

    def count(client: TestClient, sweep: dict[str, Any], borrow: float) -> int:
        status = wait(client, client.post("/api/sweeps", json=sweep).json()["id"])
        assert status["status"] == "done", status
        report = client.get(f"/api/sweeps/{status['id']}/report").json()
        assert report["costs"]["borrow_bps"] == borrow
        return int(report["checks"]["deflated_sharpe"]["metrics"]["n_trials"])

    with local_client(create_app(data_dir, processes=1)) as client:
        assert count(client, free, 0) == 4
    # A server before the fee stored requests without a borrow rate.
    with closing(sqlite3.connect(data_dir / "jobs" / "jobs.sqlite3")) as con, con:
        (request,) = con.execute("SELECT request FROM jobs").fetchone()
        old = json.loads(request)
        del old["costs"]["borrow_bps"]
        con.execute("UPDATE jobs SET request = ?", (json.dumps(old),))
    with local_client(create_app(data_dir, processes=1)) as client:
        assert count(client, free, 0) == 4  # the same trials, counted once
        assert count(client, SWEEP, 25) == 8  # another rate, other trials


def test_a_cash_rate_the_cache_does_not_cover_is_rejected(late_macro_dir: Path) -> None:
    with local_client(create_app(late_macro_dir, processes=1)) as client:
        r = client.post("/api/sweeps", json=SWEEP | {"cash_rate": "DGS3MO"})
    assert r.status_code == 422
    assert "no DGS3MO value from the 7 days before 2010-01-04" in r.text


def test_earlier_sweeps_count_oldest_first_while_all_trials_share_enough_days() -> None:
    days = pd.bdate_range("2010-01-04", periods=3000)

    def trials(fast: int, first: int, end: int) -> Trials:
        returns = pd.DataFrame(0.0, index=days[first:end], columns=pd.RangeIndex(2))
        grid = Grid.of({"slow": [50, 100]}, {"fast": fast, "ticker": "SPY", "allow_short": False})
        return Trials("ma_crossover", grid, Costs(), returns, (days[first],) * 2)

    def keys(t: Trials) -> list[Configuration]:
        return configurations(t.strategy, t.grid, t.costs, t.cash_rate)

    stored = [("a", trials(5, 0, 2000)), ("b", trials(6, 1000, 3000)), ("c", trials(7, 0, 1600))]
    own = trials(4, 0, 3000)
    sweeps = [Sweep(i, keys(t), None, None, t.returns) for i, t in stored]
    others = same_data(keys(own), own.returns, sweeps, 1512)
    assert [i for i, _ in others.counted] == ["a", "c"]
    # b shares 1,000 days with the trials of this sweep and of a
    assert others.short == (("b", 2, 1000),)


def test_report_states_default_parameters(client: TestClient) -> None:
    sweep = {"strategy": "rate_rotation", "axes": {"threshold": [0.0, 0.5]}}
    status = wait(client, client.post("/api/sweeps", json=sweep).json()["id"])
    assert status["status"] == "done", status
    report = client.get(f"/api/sweeps/{status['id']}/report").json()
    assert report["strategy"]["fixed"] == {
        "risk_on": "SPY",
        "risk_off": "IEF",
        "long_rate": "DGS10",
        "short_rate": "DGS3MO",
        "smoothing": 1,
    }
    assert report["benchmark"]["name"] == "SPY buy and hold"


def test_benchmark_does_not_limit_the_length_check(tmp_path: Path) -> None:
    # IEF lists 800 days after SPY, so the two share fewer days than a report needs. Buy
    # and hold is flat before it lists; that is not a reason to reject the sweep.
    spy = price_frame(n=N_DAYS, start="2010-01-04", seed=0)
    for ticker, df in (("SPY", spy), ("IEF", spy.iloc[800:])):
        frame = df.reset_index().assign(ticker=ticker)
        write_parquet_atomic(frame, tmp_path / "raw" / "prices" / f"{ticker}.parquet")
    with local_client(create_app(tmp_path, processes=1)) as client:
        r = client.post("/api/sweeps", json=SWEEP | {"benchmark": "IEF"})
        assert r.status_code == 202, r.text
        assert wait(client, r.json()["id"])["status"] == "done"


def test_a_gap_in_the_traded_ticker_keeps_the_traded_dates(tmp_path: Path) -> None:
    # QQQ misses a bar on which the benchmark trades. The sweep runs on QQQ's own dates,
    # as /api/backtests does, instead of a NaN row that blanks the averages (D039).
    spy = price_frame(n=N_DAYS, start="2010-01-04", seed=0)
    for ticker, df in (("SPY", spy), ("QQQ", spy.drop(spy.index[900]))):
        frame = df.reset_index().assign(ticker=ticker)
        write_parquet_atomic(frame, tmp_path / "raw" / "prices" / f"{ticker}.parquet")
    sweep = SWEEP | {"fixed": {"ticker": "QQQ"}, "benchmark": "SPY"}
    with local_client(create_app(tmp_path, processes=1)) as client:
        status = wait(client, client.post("/api/sweeps", json=sweep).json()["id"])
        assert status["status"] == "done", status
        report = client.get(f"/api/sweeps/{status['id']}/report")

    prices = load_prices(connect(tmp_path / "raw"), ["QQQ", "SPY"])
    traded = prices.close["QQQ"].notna()
    data = MarketData(prices=Prices(open=prices.open[traded], close=prices.close[traded]))
    grid = Grid.of(SWEEP["axes"], {"ticker": "QQQ", "allow_short": False})  # type: ignore[arg-type]
    trials = run_grid("ma_crossover", grid, data, processes=1)
    expected = build_report(trials, data, "SPY", Settings(), OtherSweeps())
    assert report.content == (expected.model_dump_json(indent=2) + "\n").encode()


def test_categorical_axis_reaches_the_report(client: TestClient) -> None:
    sweep = {
        "strategy": "random_signal",
        "axes": {"seed": [3, 1, 2]},
        "fixed": {"ticker": "SPY"},
        "categorical": ["seed"],
    }
    status = wait(client, client.post("/api/sweeps", json=sweep).json()["id"])
    assert status["status"] == "done", status
    sensitivity = client.get(f"/api/sweeps/{status['id']}/report").json()["checks"]["sensitivity"]
    assert sensitivity["details"]["heatmap"] is None  # seeds have no neighbours (D019)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"strategy": "nope"}, "unknown strategy"),
        ({"axes": {"window": [5]}}, "no parameter"),
        ({"axes": {"fast": [5.5]}}, "must be int"),
        ({"axes": {"fast": [10, 5]}}, "strictly increasing"),
        ({"axes": {"fast": [60, 70], "slow": [50]}}, "fast < slow"),
        ({"axes": {"fast": list(range(1, 31)), "slow": list(range(31, 61))}}, "limit is 500"),
        ({"axes": {"fast": [5], "slow": [50]}}, "a report needs at least two"),
        ({"fixed": {"ticker": "SPY", "fast": 20}}, "given both as an axis and fixed"),
        ({"categorical": ["slow2"]}, "categorical"),
        ({"fixed": {"ticker": "QQQ"}}, "no ticker data"),
        ({"fixed": {"ticker": "DGS10"}, "benchmark": "SPY"}, "no ticker data"),
        ({"axes": {"slow": [50, 2**62]}}, "within"),
        ({"start": "2015-01-01"}, "at least 1512"),
        ({"benchmark": "DGS10"}, "not a ticker"),
        ({"axes": {"ticker": ["SPY", "IEF"]}, "fixed": {}}, "set a benchmark"),
        (
            {"strategy": "rate_rotation", "axes": {"risk_off": ["IEF", "SPY"]}, "fixed": {}},
            "risk_on and risk_off must differ",
        ),
        ({"surprise": True}, "Extra inputs"),
        ({"cash_rate": "DGS10"}, "DGS3MO"),
        ({"cash_rate": 0.05}, "daily rate"),  # a yearly rate
    ],
)
def test_invalid_sweeps_are_rejected_before_queueing(
    client: TestClient, change: dict[str, Any], message: str
) -> None:
    store: JobStore = client.app.state.store  # type: ignore[attr-defined]

    def job_ids() -> list[str]:
        # Every job in any status: the runner may already have moved a wrongly queued one on.
        with closing(sqlite3.connect(store.root / "jobs.sqlite3")) as con:
            return sorted(row[0] for row in con.execute("SELECT id FROM jobs"))

    before = job_ids()
    r = client.post("/api/sweeps", json=SWEEP | change)
    assert r.status_code == 422
    assert message in r.text
    assert job_ids() == before


def test_the_trial_limit_is_checked_before_the_trials_are_listed(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unlisted(self: Grid) -> None:
        raise AssertionError("the trials were listed")

    monkeypatch.setattr(Grid, "size", property(lambda self: 2**64))
    monkeypatch.setattr(Grid, "params", unlisted)
    r = client.post("/api/sweeps", json=SWEEP)
    assert r.status_code == 422
    assert f"the grid has {2**64} trials; the limit is 500" in r.text


@pytest.mark.parametrize("job_id", ["nope", "." * 32, "A" * 32, "0" * 33])
def test_malformed_ids_are_404_without_a_lookup(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, job_id: str
) -> None:
    looked_up: list[str] = []
    monkeypatch.setattr(JobStore, "get", lambda self, i: looked_up.append(i))
    assert client.get(f"/api/sweeps/{job_id}").status_code == 404
    assert client.get(f"/api/sweeps/{job_id}/report").status_code == 404
    assert looked_up == []


def test_unknown_id_is_404(client: TestClient) -> None:
    assert client.get(f"/api/sweeps/{'0' * 32}").status_code == 404
    assert client.get(f"/api/sweeps/{'0' * 32}/report").status_code == 404


def test_queue_limit_is_429(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main, "MAX_QUEUED", 0)
    assert client.post("/api/sweeps", json=SWEEP).status_code == 429


@pytest.fixture
def late_macro_dir(tmp_path: Path) -> Path:
    """Rates that start 600 days after the prices: the length check passes on prices,
    but the trials share too few days for a report."""
    write_cache(tmp_path)
    for series_id in ("DGS10", "DGS3MO"):
        path = tmp_path / "raw" / "macro" / f"{series_id}.parquet"
        frame = pd.read_parquet(path)
        frame.iloc[600:].to_parquet(path, index=False)
    return tmp_path


def test_failed_sweep_reports_a_short_reason(late_macro_dir: Path) -> None:
    sweep = {"strategy": "rate_rotation", "axes": {"threshold": [0.0, 0.5]}}
    with local_client(create_app(late_macro_dir, processes=1)) as client:
        status = wait(client, client.post("/api/sweeps", json=sweep).json()["id"])
        assert status["status"] == "failed"
        assert "need at least 1512" in status["error"]
        assert client.get(f"/api/sweeps/{status['id']}/report").status_code == 409


def test_internal_errors_hide_details(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args: object, **kwargs: object) -> None:
        raise RuntimeError("/home/someone/secret/path")

    monkeypatch.setattr(jobs, "run_grid", boom)
    status = wait(client, client.post("/api/sweeps", json=SWEEP).json()["id"])
    assert status["status"] == "failed"
    assert status["error"] == "internal error (RuntimeError); see the server log"


def test_a_database_error_as_a_sweep_starts_fails_it_and_keeps_the_runner(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = JobStore.started
    calls: list[str] = []

    def locked_once(self: JobStore, job_id: str) -> None:
        calls.append(job_id)
        if len(calls) == 1:
            raise sqlite3.OperationalError("database is locked")
        started(self, job_id)

    monkeypatch.setattr(JobStore, "started", locked_once)
    first = client.post("/api/sweeps", json=SWEEP).json()["id"]
    second = client.post("/api/sweeps", json=SWEEP).json()["id"]
    assert wait(client, first, timeout=20)["error"] == (
        "internal error (OperationalError); see the server log"
    )
    assert wait(client, second, timeout=20)["status"] == "done"


def test_restart_keeps_finished_sweeps_fails_the_interrupted_one_and_runs_the_queued(
    tmp_path: Path,
) -> None:
    write_cache(tmp_path)
    with local_client(create_app(tmp_path, processes=1)) as client:
        done = wait(client, client.post("/api/sweeps", json=SWEEP).json()["id"])
    # What a killed server leaves behind: one sweep running, others waiting.
    running, waiting, stale = "a" * 32, "b" * 32, "c" * 32
    store = JobStore(tmp_path / "jobs")
    stored = SweepRequest.model_validate(SWEEP).model_dump_json()  # as the server stores it
    for job_id, request in [(running, stored), (waiting, stored), (stale, "{}")]:
        assert store.enqueue(job_id, "ma_crossover", request, 4, max_queued=10)
    store.started(running)
    store.close()
    with local_client(create_app(tmp_path, processes=1)) as client:
        assert client.get(f"/api/sweeps/{done['id']}/report").status_code == 200
        interrupted = client.get(f"/api/sweeps/{running}").json()
        assert interrupted["status"] == "failed"
        assert "restarted" in interrupted["error"]
        assert wait(client, waiting)["status"] == "done"
        # Its configurations are the finished sweep's, so that sweep adds none (D048).
        assert client.get(f"/api/sweeps/{waiting}/report").content == direct_report(
            tmp_path, GRID, "ma_crossover", "SPY"
        )
        # A stored request the server can no longer check fails instead of blocking the start.
        assert client.get(f"/api/sweeps/{stale}").json()["status"] == "failed"


def test_a_second_server_on_the_same_data_directory_refuses_to_start(tmp_path: Path) -> None:
    write_cache(tmp_path)
    running = "a" * 32
    with local_client(create_app(tmp_path, processes=1)) as first:
        store: JobStore = first.app.state.store  # type: ignore[attr-defined]
        assert store.enqueue(running, "ma_crossover", json.dumps(SWEEP), 4, max_queued=10)
        store.started(running)
        message = f"another server holds the data directory {re.escape(str(tmp_path))}"
        second = create_app(tmp_path, processes=1)
        with pytest.raises(RuntimeError, match=message), local_client(second):
            pass
        assert first.get(f"/api/sweeps/{running}").json()["status"] == "running"
    # The first server released the directory when it stopped.
    with local_client(create_app(tmp_path, processes=1)) as client:
        assert client.get(f"/api/sweeps/{running}").json()["status"] == "failed"


def test_store_enqueue_respects_the_limit(tmp_path: Path) -> None:
    store = JobStore(tmp_path)
    assert store.enqueue("a" * 32, "momentum", "{}", 2, max_queued=1)
    assert not store.enqueue("b" * 32, "momentum", "{}", 2, max_queued=1)
    assert store.get("b" * 32) is None
    store.close()


def test_stopping_the_server_cancels_the_sweep_and_its_workers(tmp_path: Path) -> None:
    write_cache(tmp_path)
    with local_client(create_app(tmp_path, processes=2)) as client:
        job = client.post("/api/sweeps", json=LONG_SWEEP).json()["id"]
        queued = client.post("/api/sweeps", json=LONG_SWEEP).json()["id"]
        deadline = time.monotonic() + 60
        while client.get(f"/api/sweeps/{job}").json()["done"] == 0:
            assert time.monotonic() < deadline, "sweep did not start"
            time.sleep(0.02)
        runner = client.app.state.runner  # type: ignore[attr-defined]
    assert not runner._thread.is_alive()
    assert multiprocessing.active_children() == []
    store = JobStore(tmp_path / "jobs")
    stopped, kept = store.get(job), store.get(queued)
    store.close()
    assert stopped is not None and kept is not None
    assert (stopped["status"], stopped["error"]) == ("failed", STOPPED)
    assert kept["status"] == "queued"  # the next start runs it


@pytest.mark.parametrize("host", ["127.0.0.1:8000", "localhost"])
def test_local_host_headers_are_served(client: TestClient, host: str) -> None:
    assert client.get("/api/strategies", headers={"Host": host}).status_code == 200


@pytest.mark.parametrize("host", ["attacker.example", "127.0.0.1.attacker.example"])
def test_other_host_headers_are_rejected(client: TestClient, host: str) -> None:
    # A page on another site that resolves its own name to 127.0.0.1 sends that name.
    assert client.get("/api/strategies", headers={"Host": host}).status_code == 400


def test_the_guides_p_values_of_a_sweep_run_as_written(tmp_path: Path) -> None:
    write_cache(tmp_path / "data")
    with local_client(create_app(tmp_path / "data")) as client:
        job_id = client.post("/api/sweeps", json=SWEEP).json()["id"]
        assert wait(client, job_id)["status"] == "done"
    guide = (Path(__file__).parents[2] / "docs" / "GUIDE.md").read_text(encoding="utf-8")
    code = guide.split("### The p-values")[1].split("```python\n")[1].split("```")[0]
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, capture_output=True, encoding="utf-8"
    )
    assert done.returncode == 0, done.stderr
    assert re.fullmatch(
        r"sharpe_difference: p-value \d\.\d{3}\nmean_difference: p-value \d\.\d{3}\n", done.stdout
    )
