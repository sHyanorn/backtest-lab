"""Parameter grid search that records the daily net returns of every trial.

Trials are aligned on the dates where all of them are live (METHODS.md, Conventions).
"""

import itertools
import json
import math
import multiprocessing
import os
import pickle
import signal
import sys
import threading
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from backtest_lab.engine.backtest import Costs
from backtest_lab.strategies import (
    STRATEGIES,
    MarketData,
    Strategy,
    StrategyRef,
    check_no_lookahead,
    run_strategy,
    strategy_class,
    strategy_name,
)

if TYPE_CHECKING:
    from backtest_lab.validation.ledger import Ledger

type Param = bool | int | float | str
type Params = dict[str, Param]
type TrialOutput = tuple[npt.NDArray[np.float64], pd.Timestamp | None]

FORMAT_VERSION = 1
RETURNS_FILE = "returns.parquet"
META_FILE = "trials.json"


def _is_ordered(values: Sequence[Param]) -> bool:
    return not any(isinstance(v, bool | str) for v in values)


@dataclass(frozen=True)
class Grid:
    """Every combination of the axis values, enumerated with the last axis fastest.

    Numeric axes are ordered and must be strictly increasing; bool and str axes, and
    numeric axes listed in `categorical` (such as a random seed), are categorical
    (METHODS.md Section 7, D019).
    """

    axes: tuple[tuple[str, tuple[Param, ...]], ...]
    fixed: tuple[tuple[str, Param], ...] = ()
    categorical: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        names = [name for name, _ in self.axes] + [name for name, _ in self.fixed]
        if not self.axes or len(set(names)) != len(names):
            raise ValueError("need at least one axis and unique parameter names")
        unknown = set(self.categorical) - set(self.names)
        if unknown or len(set(self.categorical)) != len(self.categorical):
            raise ValueError(f"categorical must name distinct axes, got {list(self.categorical)}")
        for (name, values), ordered in zip(self.axes, self.ordered, strict=True):
            if not values:
                raise ValueError(f"axis {name!r} is empty")
            if ordered:
                if any(b <= a for a, b in itertools.pairwise(values)):  # type: ignore[operator]
                    raise ValueError(f"numeric axis {name!r} must be strictly increasing")
            elif len(set(values)) != len(values):
                raise ValueError(f"axis {name!r} has duplicate values")

    @classmethod
    def of(
        cls,
        axes: Mapping[str, Sequence[Param]],
        fixed: Mapping[str, Param] | None = None,
        categorical: Sequence[str] = (),
    ) -> "Grid":
        return cls(
            axes=tuple((name, tuple(values)) for name, values in axes.items()),
            fixed=tuple((fixed or {}).items()),
            categorical=tuple(categorical),
        )

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.axes)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(len(values) for _, values in self.axes)

    @property
    def ordered(self) -> tuple[bool, ...]:
        return tuple(
            _is_ordered(values) and name not in self.categorical for name, values in self.axes
        )

    @property
    def varied(self) -> tuple[str, ...]:
        """The ordered axes with more than one value, the only ones with neighbours."""
        axes = zip(self.names, self.ordered, self.shape, strict=True)
        return tuple(name for name, ordered, size in axes if ordered and size > 1)

    @property
    def size(self) -> int:
        """The number of trials, exact for any grid; len() raises above sys.maxsize."""
        return math.prod(self.shape)

    def __len__(self) -> int:
        return self.size

    def params(self) -> list[Params]:
        fixed = dict(self.fixed)
        return [
            {**fixed, **dict(zip(self.names, combo, strict=True))}
            for combo in itertools.product(*(values for _, values in self.axes))
        ]

    def coords(self, trial: int) -> tuple[int, ...]:
        return tuple(int(i) for i in np.unravel_index(trial, self.shape))

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "axes": {name: list(values) for name, values in self.axes},
            "fixed": dict(self.fixed),
        }
        if self.categorical:  # omitted when empty, so earlier files are unchanged
            out["categorical"] = list(self.categorical)
        return out

    @classmethod
    def from_json(cls, obj: Mapping[str, Any]) -> "Grid":
        return cls.of(obj["axes"], obj["fixed"], obj.get("categorical", ()))


@dataclass(frozen=True)
class Trials:
    """Daily net returns of every trial: a T x N frame from the first date all are live."""

    strategy: StrategyRef
    grid: Grid
    costs: Costs
    returns: pd.DataFrame  # columns 0..N-1 in grid order
    starts: tuple[pd.Timestamp, ...]  # each trial's own Result.start
    cash_rate: float | str = 0.0  # the daily rate, or the series id (D052)
    # The ledger the trials are recorded in, and their sweep's id there (D055); not saved.
    ledger: "Ledger | None" = field(default=None, compare=False, repr=False)
    sweep: str = field(default="", compare=False, repr=False)

    def __post_init__(self) -> None:
        n = len(self.grid)
        if not self.returns.columns.equals(pd.RangeIndex(n)) or len(self.starts) != n:
            raise ValueError("need one returns column and one start per grid point")

    @property
    def params(self) -> list[Params]:
        return self.grid.params()

    def save(self, directory: Path) -> None:
        """Write `returns.parquet` and `trials.json` into `directory`."""
        directory.mkdir(parents=True, exist_ok=True)
        frame = self.returns.rename(columns=str)
        frame.index.name = "date"
        frame.to_parquet(directory / RETURNS_FILE)
        meta = {
            "format_version": FORMAT_VERSION,
            "strategy": strategy_name(self.strategy),
            "grid": self.grid.to_json(),
            "costs": asdict(self.costs),
            "cash_rate": self.cash_rate,
            "start": _iso(self.returns.index[0]),
            "end": _iso(self.returns.index[-1]),
            "n_days": len(self.returns),
            "trials": [
                {"params": params, "start": _iso(start)}
                for params, start in zip(self.params, self.starts, strict=True)
            ],
        }
        text = json.dumps(meta, indent=2) + "\n"
        (directory / META_FILE).write_text(text, encoding="utf-8", newline="\n")

    @classmethod
    def load(cls, directory: Path, strategy: Callable[..., Strategy] | None = None) -> "Trials":
        """The trials saved in `directory`, whose file holds the strategy's name alone.
        Trials of a class outside the registry need that class as `strategy` for a report or
        walk-forward analysis; a class of another name is refused."""
        meta = json.loads((directory / META_FILE).read_text(encoding="utf-8"))
        if meta["format_version"] != FORMAT_VERSION:
            raise ValueError(f"unsupported format version {meta['format_version']}")
        ref: StrategyRef = meta["strategy"]
        if strategy is not None and STRATEGIES.get(meta["strategy"]) is not strategy:
            if strategy_name(strategy) != ref:
                raise ValueError(
                    f"{directory} holds trials of {ref}, not of {strategy_name(strategy)}"
                )
            ref = strategy
        grid = Grid.from_json(meta["grid"])
        if [t["params"] for t in meta["trials"]] != grid.params():
            raise ValueError("trial parameters do not match the grid")
        returns = pd.read_parquet(directory / RETURNS_FILE)
        if list(returns.columns) != [str(i) for i in range(len(grid))]:
            raise ValueError("returns columns do not match the trials")
        returns.columns = pd.RangeIndex(len(grid))
        returns.index.name = None
        return cls(
            strategy=ref,
            grid=grid,
            costs=recorded_costs(meta["costs"]),
            returns=returns,
            starts=tuple(pd.Timestamp(t["start"]) for t in meta["trials"]),
            cash_rate=meta.get("cash_rate", 0.0),  # absent from files before D052
        )


def recorded_costs(costs: Mapping[str, Any]) -> Costs:
    """Costs as a file records them; files written before shorts paid a borrow fee
    record none, which is a rate of 0 (D056)."""
    return Costs(**{"borrow_bps": 0.0, **costs})


def _iso(ts: pd.Timestamp) -> str:
    return ts.strftime("%Y-%m-%d")


def backtest(strategy: StrategyRef, params: Params, data: MarketData, costs: Costs) -> TrialOutput:
    """Net returns over all price dates after the first, and the first live date."""
    result = run_strategy(strategy_class(strategy)(**params), data, costs)
    return result.returns.to_numpy(dtype=np.float64), result.start


def process_cpu_count() -> int | None:
    """The number of CPUs this process may use: `os.process_cpu_count()` from Python 3.13."""
    if sys.version_info >= (3, 13):
        return os.process_cpu_count()
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count()


# Market data and costs in each worker process, set once by the pool initializer
# so they are pickled once per worker instead of once per trial.
_worker_state: tuple[MarketData, Costs] | None = None


def _exit_with_parent() -> None:
    parent = multiprocessing.parent_process()
    assert parent is not None
    parent.join()  # returns once the process that started the pool is gone
    os._exit(1)


def _init_worker(data: MarketData, costs: Costs) -> None:
    global _worker_state
    _worker_state = (data, costs)
    # Ctrl+C reaches every process in the console; the parent decides what to stop.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    # A killed parent cannot terminate its workers, and under forkserver they would
    # wait for work forever.
    threading.Thread(target=_exit_with_parent, daemon=True).start()


def _warn_if_short(strategies: Sequence[Strategy], data: MarketData) -> None:
    """Warn when these of a grid's strategies leave fewer days than a report needs."""
    from backtest_lab.validation.report import Settings  # that module imports this one

    full = [s.weights(data).notna().all(axis=1).to_numpy() for s in strategies]
    days = len(data.prices.close) - 1 - max(int(np.argmax(f)) for f in full)
    if days < Settings().min_days:
        message = (
            f"these trials share at most {days} days; a report needs at least {Settings().min_days}"
        )
        warnings.warn(message, stacklevel=3)


class GridCancelled(Exception):
    """`cancel()` returned True before every trial had run."""


def _worker_backtest(job: tuple[StrategyRef, Params]) -> TrialOutput:
    assert _worker_state is not None
    return backtest(*job, *_worker_state)


def _loads(blob: bytes) -> bool:
    try:
        pickle.loads(blob)
    except (AttributeError, ImportError):
        return False
    return True


def _workers_load(pool: ProcessPoolExecutor, workers: int, strategy: StrategyRef) -> bool:
    """Whether the pool's workers can load `strategy`, which jobs carry by reference.

    A class defined in a notebook or with `python -c` pickles here but is missing from
    the workers' `__main__`, so the workers themselves load it, one call each so that
    they start together.
    """
    if isinstance(strategy, str):
        return True
    try:
        blob = pickle.dumps(strategy)
    except pickle.PicklingError:  # such as a class defined inside a function
        return False
    return all(load.result() for load in [pool.submit(_loads, blob) for _ in range(workers)])


def _start_pool(workers: int, data: MarketData, costs: Costs) -> ProcessPoolExecutor:
    method = multiprocessing.get_start_method()
    if method == "fork" and sys.version_info < (3, 14):
        # The default from Python 3.14: fork can deadlock a process with threads (D054).
        method = "forkserver"
    context = multiprocessing.get_context(method)
    return ProcessPoolExecutor(workers, context, initializer=_init_worker, initargs=(data, costs))


def _terminate_workers(pool: ProcessPoolExecutor) -> None:
    """`pool.terminate_workers()`, which Python 3.14 added, then closing this process's
    end of the pipe the workers send their results through."""
    results = pool._result_queue
    if sys.version_info >= (3, 14):
        pool.terminate_workers()
    else:
        started = list(pool._processes.values())
        pool.shutdown(wait=False, cancel_futures=True)
        for proc in started:
            proc.terminate()
    # A worker terminated while it sends a result leaves part of it in the pipe. The
    # pool's thread then waits for the rest, which never comes while this process holds
    # the pipe's write end, and Python waits for that thread at exit. Closing the private
    # `_result_queue._writer` here lets the thread read end of file once the workers are
    # gone; waiting for the running trials to finish instead could take as long as a trial.
    results._writer.close()  # type: ignore[attr-defined]


def run_grid(
    strategy: StrategyRef,
    grid: Grid,
    data: MarketData,
    costs: Costs = Costs(),  # noqa: B008 (immutable)
    *,
    processes: int | None = None,
    progress: Callable[[int, int], None] | None = None,
    cancel: Callable[[], bool] | None = None,
    ledger: "Ledger | None" = None,
) -> Trials:
    """Backtest every grid point; results do not depend on `processes`.

    `strategy` is a registered name or a strategy class. Worker processes import the
    class from its module; one they cannot load, such as a class defined in a notebook,
    runs in this process with a warning (D049, D053). Before any trial runs, the first and
    last settings must pass `check_no_lookahead` (D064), and a warning says so when they
    leave fewer days than a report needs.

    Each trial is a deterministic function of its parameters, and results are
    collected in grid order. `progress(done, total)` is called after each trial.
    `cancel()` is checked after each trial; when it returns True the worker processes
    are terminated and GridCancelled is raised. Workers are also terminated when
    collecting fails for any other reason, so none outlive the call.

    With a `ledger`, the trials are recorded in it as a new sweep, and a report on them
    counts the other sweeps it holds (D055).
    """
    cls = strategy_class(strategy)
    params = grid.params()
    for p in params:  # fail on an invalid combination before any work
        cls(**p)
    ends = [cls(**p) for p in ([params[0], params[-1]] if len(params) > 1 else params)]
    for setting in ends:
        check_no_lookahead(setting, data)
    if ledger is not None:
        ledger.check()
    _warn_if_short(ends, data)
    workers = min(processes or process_cpu_count() or 1, len(params))
    jobs = [(strategy, p) for p in params]

    outputs: list[TrialOutput] = []

    def collect(results: Iterable[TrialOutput]) -> None:
        for out in results:
            outputs.append(out)
            if progress is not None:
                progress(len(outputs), len(jobs))
            if cancel is not None and cancel() and len(outputs) < len(jobs):
                raise GridCancelled(f"cancelled after {len(outputs)} of {len(jobs)} trials")

    pooled = workers > 1
    if pooled:
        chunksize = max(1, len(jobs) // (4 * workers))
        before = set(multiprocessing.active_children())
        pool = _start_pool(workers, data, costs)
        try:
            pooled = _workers_load(pool, workers, strategy)
            if pooled:
                collect(pool.map(_worker_backtest, jobs, chunksize=chunksize))
        except BaseException:
            _terminate_workers(pool)  # do not wait for trials already handed out
            for proc in set(multiprocessing.active_children()) - before:
                proc.join(timeout=10)
            raise
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
        if not pooled:
            name = strategy_name(strategy)
            message = f"worker processes cannot load {name}, so its trials run in this process"
            warnings.warn(message, stacklevel=2)
    if not pooled:
        collect(backtest(s, p, data, costs) for s, p in jobs)

    starts = [start for _, start in outputs]
    never = [i for i, start in enumerate(starts) if start is None]
    if never:
        raise ValueError(f"trials {never} never have a valid signal")
    live = [s for s in starts if s is not None]
    dates = data.prices.close.index[1:]
    keep = dates >= max(live)
    matrix = np.column_stack([r for r, _ in outputs])[keep]
    # By column, as pandas 3 and Parquet files hold it. pandas 2 would keep the order by row,
    # over which the statistics differ in the last digits.
    matrix = np.asfortranarray(matrix)
    returns = pd.DataFrame(matrix, index=dates[keep], columns=pd.RangeIndex(len(params)))
    trials = Trials(
        strategy=strategy,
        grid=grid,
        costs=costs,
        returns=returns,
        starts=tuple(live),
        cash_rate=data.prices.recorded_cash_rate,
    )
    if ledger is None:
        return trials
    return replace(trials, ledger=ledger, sweep=ledger.record(trials))
