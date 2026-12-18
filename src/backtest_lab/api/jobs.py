"""Background parameter sweeps: state in SQLite, results on disk, one sweep at a time
(D017, D018)."""

import json
import logging
import os
import queue
import sqlite3
import sys
import threading
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from backtest_lab.api.params import specs, symbols
from backtest_lab.engine.backtest import Costs
from backtest_lab.strategies import MarketData, strategy_name
from backtest_lab.validation.report import Settings, build_report
from backtest_lab.validation.search import META_FILE, Grid, GridCancelled, Param, Trials, run_grid

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl

log = logging.getLogger(__name__)

LOCK_FILE = "server.lock"
REPORT_FILE = "report.json"
TRIALS_DIR = "trials"
STOPPED = "the server stopped before this sweep finished"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    strategy TEXT NOT NULL,
    request TEXT NOT NULL,
    n_trials INTEGER NOT NULL,
    done INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    selected_trial INTEGER,
    selected_params TEXT,
    verdict TEXT
)
"""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@contextmanager
def lock_directory(root: Path) -> Iterator[None]:
    """Hold an exclusive lock on the data directory, so that a second server on it stops
    before it marks this one's running sweep failed (D047)."""
    root.mkdir(parents=True, exist_ok=True)
    fd = os.open(root / LOCK_FILE, os.O_RDWR | os.O_CREAT)
    try:
        try:
            if sys.platform == "win32":
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise RuntimeError(
                f"another server holds the data directory {root.absolute()}"
            ) from None
        try:
            yield
        finally:
            if sys.platform == "win32":
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    finally:
        os.close(fd)


class JobStore:
    """Job rows in `<root>/jobs.sqlite3` and each job's files in `<root>/<id>/`."""

    def __init__(self, root: Path) -> None:
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        # One connection shared by the request threads and the runner, serialized by a lock.
        self._db = sqlite3.connect(
            root / "jobs.sqlite3", check_same_thread=False, isolation_level=None
        )
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        self._db.execute(_SCHEMA)

    def _write(self, sql: str, args: tuple[Any, ...]) -> int:
        with self._lock:
            return self._db.execute(sql, args).rowcount

    def _read_one(self, sql: str, args: tuple[Any, ...]) -> sqlite3.Row | None:
        with self._lock:
            row: sqlite3.Row | None = self._db.execute(sql, args).fetchone()
            return row

    def directory(self, job_id: str) -> Path:
        return self.root / job_id

    def fail_running(self, reason: str) -> int:
        """Mark the job a previous server process left running as failed."""
        return self._write(
            "UPDATE jobs SET status = 'failed', error = ?, finished_at = ? "
            "WHERE status = 'running'",
            (reason, _now()),
        )

    def queued(self) -> list[tuple[str, str]]:
        """Id and stored request of every waiting job, oldest first."""
        with self._lock:
            rows = self._db.execute(
                "SELECT id, request FROM jobs WHERE status = 'queued' ORDER BY rowid"
            ).fetchall()
        return [(row["id"], row["request"]) for row in rows]

    def enqueue(
        self, job_id: str, strategy: str, request: str, n_trials: int, max_queued: int
    ) -> bool:
        """Add a queued job unless `max_queued` jobs are already waiting."""
        with self._lock:
            (waiting,) = self._db.execute(
                "SELECT COUNT(*) FROM jobs WHERE status = 'queued'"
            ).fetchone()
            if waiting >= max_queued:
                return False
            self._db.execute(
                "INSERT INTO jobs (id, status, strategy, request, n_trials, created_at) "
                "VALUES (?, 'queued', ?, ?, ?, ?)",
                (job_id, strategy, request, n_trials, _now()),
            )
            return True

    def get(self, job_id: str) -> dict[str, Any] | None:
        row = self._read_one("SELECT * FROM jobs WHERE id = ?", (job_id,))
        if row is None:
            return None
        out = dict(row)
        out["selected_params"] = (
            json.loads(out["selected_params"]) if out["selected_params"] else None
        )
        return out

    def started(self, job_id: str) -> None:
        self._write(
            "UPDATE jobs SET status = 'running', started_at = ? WHERE id = ?", (_now(), job_id)
        )

    def progress(self, job_id: str, done: int) -> None:
        self._write("UPDATE jobs SET done = ? WHERE id = ?", (done, job_id))

    def finished(self, job_id: str, trial: int, params: dict[str, Any], verdict: str) -> None:
        self._write(
            "UPDATE jobs SET status = 'done', finished_at = ?, selected_trial = ?, "
            "selected_params = ?, verdict = ? WHERE id = ?",
            (_now(), trial, json.dumps(params), verdict, job_id),
        )

    def stored_trials(self, tickers: set[str]) -> Iterator[tuple[str, Trials]]:
        """Id and trials of every finished sweep that traded one of `tickers`, oldest first,
        skipping those whose results were deleted."""
        with self._lock:
            rows = self._db.execute(
                "SELECT id FROM jobs WHERE status = 'done' ORDER BY rowid"
            ).fetchall()
        for row in rows:
            directory = self.directory(row["id"]) / TRIALS_DIR
            if not (directory / META_FILE).exists():
                continue
            meta = json.loads((directory / META_FILE).read_text(encoding="utf-8"))
            if tickers & symbols(meta["strategy"], Grid.from_json(meta["grid"]).params(), "ticker"):
                yield row["id"], Trials.load(directory)

    def failed(self, job_id: str, error: str) -> None:
        self._write(
            "UPDATE jobs SET status = 'failed', error = ?, finished_at = ? WHERE id = ?",
            (error, _now(), job_id),
        )

    def close(self) -> None:
        with self._lock:
            self._db.close()


type Configuration = tuple[str, tuple[tuple[str, Param], ...], Costs, float | str]


def _configurations(trials: Trials) -> list[Configuration]:
    """Each trial's strategy, parameters with defaults filled, costs and cash rate."""
    name = strategy_name(trials.strategy)
    spec = specs(name)
    return [
        (
            name,
            tuple((s.name, p.get(s.name, s.default)) for s in spec),
            trials.costs,
            trials.cash_rate,
        )
        for p in trials.params
    ]


def same_data(
    trials: Trials, stored: Iterable[tuple[str, Trials]], min_days: int
) -> list[tuple[str, pd.DataFrame]]:
    """The trials of earlier sweeps a report counts (METHODS.md Section 5), taken oldest
    first: those of each sweep whose configurations are not counted yet, when its trials
    share at least `min_days` dates with this sweep's and with those already counted."""
    seen, dates = set(_configurations(trials)), trials.returns.index
    counted: list[tuple[str, pd.DataFrame]] = []
    for job_id, earlier in stored:
        keys = _configurations(earlier)
        new = [i for i, key in enumerate(keys) if key not in seen]
        shared = dates.intersection(earlier.returns.index)
        if new and len(shared) >= min_days:
            dates = shared
            counted.append((job_id, earlier.returns.iloc[:, new]))
            seen.update(keys[i] for i in new)
    return counted


@dataclass(frozen=True)
class SweepJob:
    id: str
    strategy: str
    grid: Grid
    data: MarketData
    costs: Costs
    benchmark: str


class Runner:
    """Runs queued sweeps one at a time on a background thread; each sweep uses a
    process pool (run_grid)."""

    def __init__(self, store: JobStore, processes: int | None = None) -> None:
        self.store = store
        self.processes = processes
        self._queue: queue.Queue[SweepJob | None] = queue.Queue()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="sweep-runner", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def submit(self, job: SweepJob) -> None:
        self._queue.put(job)

    def stop(self, timeout: float = 30.0) -> bool:
        """Cancel the running sweep, terminating its workers, and leave queued ones
        waiting for the next start. True once the thread has stopped."""
        self._stop.set()
        self._queue.put(None)
        self._thread.join(timeout)
        return not self._thread.is_alive()

    def _loop(self) -> None:
        while (job := self._queue.get()) is not None and not self._stop.is_set():
            self._run(job)

    def _run(self, job: SweepJob) -> None:
        store = self.store
        total = len(job.grid)
        step = max(1, total // 100)  # about 100 progress writes per sweep

        def progress(done: int, _total: int) -> None:
            if done % step == 0 or done == total:
                store.progress(job.id, done)

        try:
            store.started(job.id)
            trials = run_grid(
                job.strategy,
                job.grid,
                job.data,
                job.costs,
                processes=self.processes,
                progress=progress,
                cancel=self._stop.is_set,
            )
            settings = Settings()
            traded = symbols(job.strategy, trials.params, "ticker")
            earlier = same_data(trials, store.stored_trials(traded), settings.min_days)
            report = build_report(trials, job.data, job.benchmark, settings, earlier)
            directory = store.directory(job.id)
            trials.save(directory / TRIALS_DIR)
            tmp = directory / (REPORT_FILE + ".tmp")
            tmp.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")
            os.replace(tmp, directory / REPORT_FILE)
            store.finished(
                job.id, report.selected.trial, dict(report.selected.params), report.overall.verdict
            )
        except GridCancelled:
            store.failed(job.id, STOPPED)
        except ValueError as exc:  # an expected limit, such as too few aligned days
            log.warning("sweep %s failed: %s", job.id, exc)
            store.failed(job.id, str(exc))
        except Exception as exc:
            log.exception("sweep %s failed", job.id)
            store.failed(job.id, f"internal error ({type(exc).__name__}); see the server log")
