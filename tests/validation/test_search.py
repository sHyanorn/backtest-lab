import json
import multiprocessing
import re
import subprocess
import sys
import time
import warnings
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from backtest_lab.engine.backtest import Costs, Orders, Prices, run
from backtest_lab.strategies import (
    MarketData,
    MovingAverageCrossover,
    RandomSignal,
    strategy_name,
)
from backtest_lab.validation.search import META_FILE, Grid, GridCancelled, Trials, run_grid
from backtest_lab.validation.sensitivity import neighbours
from tests.factories import synthetic_market

GRID = Grid.of({"fast": [5, 10], "slow": [20, 40], "allow_short": [False, True]}, {"ticker": "SPY"})
ROOT = Path(__file__).parents[2]

# A strategy defined as in a notebook: in a __main__ that has no file to import.
NOTEBOOK = """
from dataclasses import dataclass

import pandas as pd

from backtest_lab.strategies import MarketData
from backtest_lab.validation.search import Grid, run_grid
from tests.factories import synthetic_market


@dataclass(frozen=True)
class AboveAverage:
    ticker: str = "SPY"
    days: int = 20

    @property
    def warmup(self) -> int:
        return self.days - 1

    def weights(self, data: MarketData) -> pd.DataFrame:
        close = data.prices.close[self.ticker]
        average = close.rolling(self.days).mean()
        return (close > average).astype(float).where(average.notna()).to_frame(self.ticker)


data = synthetic_market(n=200)
grid = Grid.of({"days": [5, 10, 20]})
one = run_grid(AboveAverage, grid, data, processes=1)
two = run_grid(AboveAverage, grid, data, processes=2)
pd.testing.assert_frame_equal(two.returns, one.returns, check_exact=True)
assert two.starts == one.starts
"""


# Each trial takes a second in a worker. The cancel keeps the interpreter lock for 3 s, so
# the pool's thread cannot read the result a worker sends meanwhile, and the worker is
# terminated while it sends it.
CANCEL = """
import sys
import time

from backtest_lab.validation.search import Grid, GridCancelled, run_grid
from tests.factories import synthetic_market
from tests.validation.test_search import SlowCrossover


def busy(seconds):
    sys.setswitchinterval(seconds)
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        pass
    return True


try:
    run_grid(
        SlowCrossover,
        Grid.of({"fast": [2, 3, 4, 5]}, {"slow": 300, "seconds": 1}),
        synthetic_market(n=100_000),
        processes=2,
        cancel=lambda: busy(3),
    )
except GridCancelled:
    pass
"""


@dataclass(frozen=True)
class DipBuyer:
    """Long above the average, entering at a limit under the last close (D057)."""

    ticker: str = "SPY"
    days: int = 20
    dip: float = 0.005

    @property
    def warmup(self) -> int:
        return self.days - 1

    def weights(self, data: MarketData) -> pd.DataFrame:
        close = data.prices.close[self.ticker]
        average = close.rolling(self.days).mean()
        return (close > average).astype(float).where(average.notna()).to_frame(self.ticker)

    def orders(self, data: MarketData) -> Orders:
        limit = data.prices.close[[self.ticker]] * (1 - self.dip)
        return Orders(limit=limit.where(self.weights(data) > 0))


@dataclass(frozen=True)
class LowBuyer(DipBuyer):
    """DipBuyer with its limit at the next day's low, which no close knows."""

    def orders(self, data: MarketData) -> Orders:
        assert data.prices.low is not None
        low = data.prices.low[[self.ticker]].shift(-1)
        return Orders(limit=low.where(self.weights(data) > 0))


@dataclass(frozen=True)
class AddOnBuyer(DipBuyer):
    """DipBuyer with a limit at the next day's low on the closes where it stays long, so
    its limit prices change on closes where its weights do not."""

    def orders(self, data: MarketData) -> Orders:
        assert data.prices.low is not None
        weights = self.weights(data)
        low = data.prices.low[[self.ticker]].shift(-1)
        return Orders(limit=low.where((weights > 0) & (weights == weights.shift())))


@dataclass(frozen=True)
class SparseDipBuyer(DipBuyer):
    """DipBuyer whose limit frame has rows only for the closes that set a limit."""

    def orders(self, data: MarketData) -> Orders:
        limit = data.prices.close[[self.ticker]] * (1 - self.dip)
        return Orders(limit=limit.where(self.weights(data) > 0).dropna())


@dataclass(frozen=True)
class StopLossBuyer(DipBuyer):
    """DipBuyer whose positions exit `loss` under their entry price or `profit` over it."""

    loss: float = 0.01
    profit: float = 0.02

    def orders(self, data: MarketData) -> Orders:
        flat = self.weights(data) * 0
        return replace(
            super().orders(data), stop_loss=flat + self.loss, take_profit=flat + self.profit
        )


@dataclass(frozen=True)
class PeekingStopBuyer(StopLossBuyer):
    """StopLossBuyer with its stop-loss set from the next day's close, which no close
    knows."""

    def orders(self, data: MarketData) -> Orders:
        close = data.prices.close[[self.ticker]]
        loss = (close.shift(-1) / close - 1).abs() + 0.001
        return replace(super().orders(data), stop_loss=loss.where(self.weights(data) > 0))


@dataclass(frozen=True)
class SlowCrossover(MovingAverageCrossover):
    """A crossover whose weights take `seconds` to compute in a worker process."""

    seconds: int = 0

    def weights(self, data: MarketData) -> pd.DataFrame:
        if multiprocessing.parent_process() is not None:
            time.sleep(self.seconds)
        return super().weights(data)


def test_grid_enumerates_last_axis_fastest() -> None:
    params = GRID.params()
    assert len(GRID) == len(params) == 8
    assert GRID.shape == (2, 2, 2)
    assert params[0] == {"ticker": "SPY", "fast": 5, "slow": 20, "allow_short": False}
    assert params[1] == {"ticker": "SPY", "fast": 5, "slow": 20, "allow_short": True}
    assert params[2]["slow"] == 40
    assert params[7] == {"ticker": "SPY", "fast": 10, "slow": 40, "allow_short": True}
    assert GRID.coords(6) == (1, 1, 0)
    assert GRID.ordered == (True, True, False)


@pytest.mark.parametrize(
    ("axes", "fixed"),
    [
        ({}, {}),
        ({"fast": []}, {}),
        ({"fast": [10, 5]}, {}),
        ({"fast": [5, 5]}, {}),
        ({"allow_short": [True, True]}, {}),
        ({"fast": [5]}, {"fast": 5}),
    ],
)
def test_grid_rejects_invalid_axes(axes: dict[str, list[int]], fixed: dict[str, int]) -> None:
    with pytest.raises(ValueError, match=r"axis|axes"):
        Grid.of(axes, fixed)


def test_grid_json_round_trip() -> None:
    assert Grid.from_json(GRID.to_json()) == GRID
    assert "categorical" not in GRID.to_json()  # files written before D019 are unchanged
    seeds = Grid.of({"seed": [3, 1, 2]}, {"hold": 5}, categorical=["seed"])
    assert Grid.from_json(seeds.to_json()) == seeds


def test_numeric_axis_can_be_categorical() -> None:
    grid = Grid.of({"seed": [3, 1, 2], "hold": [5, 10]}, categorical=["seed"])
    assert grid.ordered == (False, True)
    # Seeds have no neighbours; only the ordered axis varies around a trial.
    assert neighbours(grid, grid.params().index({"seed": 1, "hold": 5}), radius=1) == (3,)


@pytest.mark.parametrize(
    ("axes", "categorical"),
    [
        ({"seed": [1, 1]}, ["seed"]),
        ({"seed": [1, 2]}, ["hold"]),
        ({"seed": [1, 2]}, ["seed", "seed"]),
    ],
)
def test_grid_rejects_invalid_categorical(
    axes: dict[str, list[int]], categorical: list[str]
) -> None:
    with pytest.raises(ValueError):
        Grid.of(axes, categorical=categorical)


def test_trials_are_backtests_aligned_on_the_latest_start() -> None:
    data = synthetic_market(n=200)
    trials = run_grid("ma_crossover", GRID, data, processes=1)
    assert trials.returns.shape[1] == 8
    # slow = 40 has the longest warm-up, so every trial is live from its start
    slow = run(MovingAverageCrossover(fast=5, slow=40).weights(data), data.prices)
    assert slow.start is not None
    assert trials.returns.index[0] == slow.start == max(trials.starts)
    for i, params in enumerate(trials.params):
        result = run(MovingAverageCrossover(**params).weights(data), data.prices)  # type: ignore[arg-type]
        assert trials.starts[i] == result.start
        expected = result.returns[result.returns.index >= slow.start].to_numpy()
        np.testing.assert_array_equal(trials.returns[i].to_numpy(), expected)


@pytest.mark.parametrize("processes", [1, 2])
@pytest.mark.parametrize("cls", [DipBuyer, StopLossBuyer])
def test_trials_of_a_strategy_with_orders_fill_at_its_prices(
    processes: int, cls: type[DipBuyer]
) -> None:
    data = synthetic_market(n=200)
    grid = Grid.of({"days": [10, 20], "dip": [0.002, 0.005]})
    trials = run_grid(cls, grid, data, processes=processes)
    for i, params in enumerate(trials.params):
        strategy = cls(**params)  # type: ignore[arg-type]
        weights = strategy.weights(data)
        result = run(weights, data.prices, orders=strategy.orders(data))
        expected = result.returns.loc[trials.returns.index].to_numpy()
        np.testing.assert_array_equal(trials.returns[i].to_numpy(), expected)
        at_open = run(weights, data.prices).returns.loc[trials.returns.index].to_numpy()
        assert not np.array_equal(expected, at_open)


def test_a_search_refuses_order_prices_that_read_later_data() -> None:
    data = synthetic_market(n=200)
    assert data.prices.low is not None
    calls: list[tuple[int, int]] = []
    with pytest.raises(ValueError) as info:
        run_grid(
            LowBuyer,
            Grid.of({"days": [10, 20]}),
            data,
            processes=1,
            progress=lambda *a: calls.append(a),
        )
    named = "LowBuyer(ticker='SPY', days=10, dip=0.005) gives other limit prices at the close of "
    message = str(info.value)
    assert message.startswith(named)
    close = pd.Timestamp(message[len(named) :][:10])
    next_low = float(data.prices.low["SPY"].iloc[data.prices.close.index.searchsorted(close) + 1])
    assert message.startswith(
        f"{named}{close:%Y-%m-%d} when the data end there: {{'SPY': nan}} where all the data"
        f" give {{'SPY': {next_low!r}}}"
    )
    assert calls == []  # before any trial


def test_a_search_refuses_order_prices_that_read_later_data_where_the_weights_hold() -> None:
    strategy = AddOnBuyer(days=10)
    with pytest.raises(ValueError, match=f"^{re.escape(repr(strategy))} gives other limit prices"):
        run_grid(AddOnBuyer, Grid.of({"days": [10]}), synthetic_market(n=200), processes=1)


def test_a_search_refuses_distances_that_read_later_data() -> None:
    strategy = PeekingStopBuyer(days=10)
    with pytest.raises(
        ValueError, match=f"^{re.escape(repr(strategy))} gives other stop-loss distances"
    ):
        run_grid(PeekingStopBuyer, Grid.of({"days": [10]}), synthetic_market(n=200), processes=1)


def test_a_search_refuses_orders_without_a_row_per_price_date_as_a_backtest_does() -> None:
    with pytest.raises(ValueError, match=r"^orders must have one row per price date$"):
        run_grid(SparseDipBuyer, Grid.of({"days": [20]}), synthetic_market(n=300), processes=1)


def test_results_do_not_depend_on_the_number_of_processes() -> None:
    data = synthetic_market(n=200)
    one = run_grid("ma_crossover", GRID, data, processes=1)
    two = run_grid("ma_crossover", GRID, data, processes=2)
    pd.testing.assert_frame_equal(one.returns, two.returns, check_exact=True)
    assert one.starts == two.starts


def test_a_strategy_the_workers_cannot_load_runs_in_this_process() -> None:
    done = subprocess.run(
        [sys.executable, "-c", NOTEBOOK], cwd=ROOT, capture_output=True, text=True, timeout=120
    )
    assert done.returncode == 0, done.stderr
    warning = "worker processes cannot load AboveAverage, so its trials run in this process"
    assert done.stderr.count(f"UserWarning: {warning}\n") == 1
    # A class the workers can import runs in them, without the warning.
    with warnings.catch_warnings(action="error"):
        run_grid(MovingAverageCrossover, GRID, synthetic_market(n=1600), processes=2)


@pytest.mark.parametrize(("listed", "days"), [(0, 1511), (261, 1250)])
def test_a_grid_too_short_for_a_report_says_so_before_it_runs(
    monkeypatch: pytest.MonkeyPatch, listed: int, days: int
) -> None:
    # The slowest average needs 39 closes and the first return one more, from the first
    # price or from the day the ticker lists.
    data = synthetic_market(n=1551)
    if listed:
        p = data.prices
        priced = pd.Series(np.arange(1551) >= listed, p.close.index)
        data = MarketData(
            Prices(open=p.open.where(priced, axis=0), close=p.close.where(priced, axis=0))
        )

    def refuse(*args: Any) -> Any:
        raise RuntimeError("a trial ran")

    monkeypatch.setattr("backtest_lab.validation.search.backtest", refuse)
    grid = Grid.of({"fast": [5], "slow": [20, 40]})
    message = f"these trials share at most {days} days; a report needs at least 1512"
    with pytest.warns(UserWarning, match=message), pytest.raises(RuntimeError, match="ran"):
        run_grid("ma_crossover", grid, data, processes=1)


def test_a_grid_long_enough_for_a_report_gives_no_warning() -> None:
    with warnings.catch_warnings(action="error"):
        trials = run_grid(
            "ma_crossover", Grid.of({"slow": [40]}, {"fast": 5}), synthetic_market(n=1552)
        )
    assert len(trials.returns) == 1512


def test_progress_reports_every_trial() -> None:
    calls: list[tuple[int, int]] = []
    run_grid(
        "ma_crossover",
        GRID,
        synthetic_market(n=100),
        processes=1,
        progress=lambda *a: calls.append(a),
    )
    assert calls == [(i, 8) for i in range(1, 9)]


def test_costs_are_on_by_default() -> None:
    data = synthetic_market(n=100)
    trials = run_grid("ma_crossover", GRID, data, processes=1)
    free = run_grid("ma_crossover", GRID, data, Costs(0.0, 0.0), processes=1)
    assert trials.costs == Costs()
    assert (trials.returns.sum() < free.returns.sum()).all()


def test_invalid_combination_fails_before_running() -> None:
    grid = Grid.of({"fast": [5, 30], "slow": [20]})
    calls: list[tuple[int, int]] = []
    with pytest.raises(ValueError, match="fast < slow"):
        run_grid(
            "ma_crossover",
            grid,
            synthetic_market(n=50),
            processes=1,
            progress=lambda *a: calls.append(a),
        )
    assert calls == []  # the valid first trial did not run
    with pytest.raises(ValueError, match="unknown strategy"):
        run_grid("nope", grid, synthetic_market(n=50), processes=1)


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    trials = run_grid("ma_crossover", GRID, synthetic_market(n=100), Costs(2.0, 3.0), processes=1)
    trials.save(tmp_path / "job")
    loaded = Trials.load(tmp_path / "job")
    pd.testing.assert_frame_equal(
        loaded.returns, trials.returns, check_exact=True, check_freq=False
    )
    assert loaded.grid == trials.grid
    assert loaded.costs == trials.costs
    assert loaded.strategy == trials.strategy
    assert loaded.starts == trials.starts


def test_load_takes_the_class_the_trials_were_run_with_and_no_other(tmp_path: Path) -> None:
    data = synthetic_market(n=100)
    for name, strategy in (("name", "ma_crossover"), ("class", MovingAverageCrossover)):
        trials = run_grid(strategy, GRID, data, processes=1)
        trials.save(tmp_path / name)
        assert Trials.load(tmp_path / name, MovingAverageCrossover).strategy == strategy
        with pytest.raises(ValueError, match=f"{strategy_name(strategy)}, not of RandomSignal"):
            Trials.load(tmp_path / name, RandomSignal)


def test_trials_record_the_cash_rate(tmp_path: Path) -> None:
    prices = synthetic_market(n=100).prices
    series = pd.Series(1e-4, index=prices.close.index, name="DGS3MO")
    cases: list[tuple[float | pd.Series, float | str]] = [
        (0.0, 0.0),
        (2e-4, 2e-4),
        (series, "DGS3MO"),
    ]
    for rate, recorded in cases:
        data = MarketData(replace(prices, cash_rate=rate))
        trials = run_grid("ma_crossover", GRID, data, processes=1)
        trials.save(tmp_path / str(recorded))
        meta = json.loads((tmp_path / str(recorded) / META_FILE).read_text(encoding="utf-8"))
        loaded = Trials.load(tmp_path / str(recorded))
        assert trials.cash_rate == meta["cash_rate"] == loaded.cash_rate == recorded
    # Files written before the rate was recorded read as 0.
    meta.pop("cash_rate")
    (tmp_path / "DGS3MO" / META_FILE).write_text(json.dumps(meta), encoding="utf-8")
    assert Trials.load(tmp_path / "DGS3MO").cash_rate == 0.0


def test_trials_record_the_borrow_rate(tmp_path: Path) -> None:
    data = synthetic_market(n=100)
    for name, rate in (("number", 300.0), ("tickers", {"SPY": 300.0})):
        trials = run_grid("ma_crossover", GRID, data, Costs(borrow_bps=rate), processes=1)
        trials.save(tmp_path / name)
        assert Trials.load(tmp_path / name).costs == Costs(borrow_bps=rate)
    # Files written before shorts paid a borrow fee record none and read as 0.
    meta = json.loads((tmp_path / "number" / META_FILE).read_text(encoding="utf-8"))
    del meta["costs"]["borrow_bps"]
    (tmp_path / "number" / META_FILE).write_text(json.dumps(meta), encoding="utf-8")
    assert Trials.load(tmp_path / "number").costs == Costs(borrow_bps=0.0)


@pytest.mark.parametrize("processes", [1, 2])
def test_cancel_stops_the_search_and_its_workers(processes: int) -> None:
    grid = Grid.of({"seed": list(range(200))}, {"ticker": "SPY"}, categorical=["seed"])
    seen: list[int] = []
    with pytest.raises(GridCancelled):
        run_grid(
            "random_signal",
            grid,
            synthetic_market(n=300),
            processes=processes,
            progress=lambda done, total: seen.append(done),
            cancel=lambda: len(seen) >= 3,
        )
    assert len(seen) < len(grid)
    assert multiprocessing.active_children() == []


def test_cancel_terminates_trials_already_handed_out() -> None:
    grid = Grid.of({"seconds": [0, 60]})
    started = time.monotonic()
    with pytest.raises(GridCancelled):
        run_grid(SlowCrossover, grid, synthetic_market(n=100), processes=2, cancel=lambda: True)
    assert time.monotonic() - started < 30
    assert multiprocessing.active_children() == []


def test_python_exits_after_a_cancel_that_terminates_a_worker_sending_results() -> None:
    runs = [subprocess.Popen([sys.executable, "-c", CANCEL], cwd=ROOT) for _ in range(2)]
    deadline = time.monotonic() + 25
    exits = []
    for proc in runs:
        try:
            exits.append(proc.wait(timeout=max(0.0, deadline - time.monotonic())))
        except subprocess.TimeoutExpired:
            proc.kill()
            exits.append(proc.wait())
    assert exits == [0, 0]


def test_grid_size_is_exact_without_listing_the_trials() -> None:
    # 2**64 points, which a 64-bit product wraps to 0; params() is never called on it
    axis = tuple(range(2**16))
    grid = Grid(axes=tuple((name, axis) for name in ("a", "b", "c", "d")))
    assert grid.size == 2**64
    with pytest.raises(OverflowError):
        len(grid)  # beyond what len() can return, so it cannot wrap either
