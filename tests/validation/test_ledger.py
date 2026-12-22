import importlib
import json
import runpy
import shutil
import sys
from dataclasses import dataclass, make_dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from backtest_lab.engine.backtest import Costs
from backtest_lab.strategies import MarketData, MovingAverageCrossover, StrategyRef
from backtest_lab.validation.ledger import Ledger
from backtest_lab.validation.report import Settings, build_report
from backtest_lab.validation.search import Grid, Trials, run_grid
from tests.factories import synthetic_market

SETTINGS = Settings(is_days=500, oos_days=250)
DATA = synthetic_market(n=1200, seed=3)
FIRST = Grid.of({"fast": [5, 10], "slow": [40, 60]}, {"ticker": "SPY"})
SECOND = Grid.of({"fast": [15, 20, 25], "slow": [80, 100]}, {"ticker": "SPY"})

# A strategy in a file of its own, as README shows, which a test edits and imports again.
SOURCE = """
from dataclasses import dataclass

import pandas as pd

from backtest_lab.strategies import MarketData

K = 1.0


@dataclass(frozen=True)
class AboveAverage:
    ticker: str = "SPY"
    days: int = 20

    @property
    def warmup(self) -> int:
        return self.days - 1

    def weights(self, data: MarketData) -> pd.DataFrame:
        close = data.prices.close[self.ticker]
        average = K * close.rolling(self.days).mean()
        return (close > average).astype(float).where(average.notna()).to_frame(self.ticker)
"""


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


def counted(trials: Trials) -> tuple[int, str]:
    """The trials a report on `trials` counts, and its DSR summary."""
    dsr = build_report(trials, DATA, "SPY", SETTINGS).checks.deflated_sharpe
    return dsr.metrics.n_trials, dsr.summary


def run(strategy: StrategyRef, grid: Grid, ledger: Ledger) -> Trials:
    return run_grid(strategy, grid, DATA, processes=1, ledger=ledger)


def test_two_grids_in_one_ledger_count_each_other(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "ledger")
    first, second = run("ma_crossover", FIRST, ledger), run("ma_crossover", SECOND, ledger)
    n, summary = counted(second)
    assert n == 4 + 6
    assert "are this sweep's 6 and 4 from 1 other sweep on the same data (sweep 1: 4)" in summary
    # A report built after a later grid counts that grid too.
    assert counted(first)[0] == 4 + 6
    assert (tmp_path / "ledger" / "sweeps.jsonl").read_text().count("\n") == 2
    stored = Trials.load(tmp_path / "ledger" / "2").returns
    pd.testing.assert_frame_equal(stored, second.returns, check_exact=True, check_freq=False)


def test_a_ledger_with_no_other_sweep_says_so(tmp_path: Path) -> None:
    n, summary = counted(run("ma_crossover", FIRST, Ledger(tmp_path)))
    assert n == 4
    assert summary.endswith(
        " The 4 settings are this sweep's alone; no other sweep on the same data adds any."
    )


def test_a_report_names_the_sweeps_whose_results_were_deleted(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path)
    first = run("ma_crossover", FIRST, ledger)
    second = run("ma_crossover", SECOND, ledger)
    shutil.rmtree(tmp_path / first.sweep)
    n, summary = counted(second)
    assert n == 6
    assert summary.endswith(
        " The 6 settings are this sweep's alone. The count may leave out up to 4 settings of "
        "1 other sweep whose results were deleted (sweep 1: 4)."
    )


def test_a_grid_rerun_after_a_deletion_claims_nothing_left_out(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path)
    run("ma_crossover", FIRST, ledger)
    shutil.rmtree(tmp_path / "1")
    n, summary = counted(run("ma_crossover", FIRST, ledger))
    assert n == 4
    assert summary.endswith(" no other sweep on the same data adds any.")


def test_a_sweep_that_shares_too_few_days_is_named(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path)
    first = run("ma_crossover", FIRST, ledger)
    run("ma_crossover", Grid.of({"fast": [5, 10], "slow": [500]}, {"ticker": "SPY"}), ledger)
    n, summary = counted(first)
    assert n == 4
    assert summary.endswith(
        " The 4 settings are this sweep's alone. It does not count 1 other sweep that shares "
        "fewer than the 750 days a report needs (sweep 2: 2 settings, 700 days)."
    )


def test_a_rerun_counts_once_and_a_changed_module_constant_counts_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = Ledger(tmp_path / "ledger")
    grid = Grid.of({"days": [10, 20, 30]})
    path = tmp_path / "ledger_strategy.py"
    path.write_text(SOURCE)
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.setattr(sys, "dont_write_bytecode", True)  # so the reload reads the edit
    module = importlib.import_module("ledger_strategy")
    run(module.AboveAverage, grid, ledger)
    assert counted(run(module.AboveAverage, grid, ledger))[0] == 3  # the same code again
    path.write_text(SOURCE.replace("K = 1.0", "K = 1.02"))
    module = importlib.reload(module)
    assert counted(run(module.AboveAverage, grid, ledger))[0] == 3 + 3


def test_a_registered_strategy_by_name_or_by_class_is_one_strategy(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path)
    run("ma_crossover", FIRST, ledger)
    assert counted(run(MovingAverageCrossover, FIRST, ledger))[0] == 4


def test_a_default_written_out_or_omitted_is_one_setting(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path)
    run(AboveAverage, Grid.of({"days": [10, 20, 30]}), ledger)
    assert (
        counted(run(AboveAverage, Grid.of({"days": [10, 20, 30]}, {"ticker": "SPY"}), ledger))[0]
        == 3
    )


def _warmup(self: Any) -> int:
    return int(self.days) - 1


def _weights(self: Any, data: MarketData) -> pd.DataFrame:
    close = data.prices.close["SPY"]
    average = close.rolling(self.days).mean()
    return (close > average).astype(float).where(average.notna()).to_frame("SPY")


def test_a_strategy_without_source_counts_once_when_its_returns_repeat(tmp_path: Path) -> None:
    # A class made without a class statement has no source to read, like one defined in
    # a notebook; its returns show that a rerun repeats the same trials.
    made = make_dataclass(
        "Made",
        [("days", int, 20)],
        namespace={"warmup": property(_warmup), "weights": _weights},
        frozen=True,
    )
    ledger, grid = Ledger(tmp_path), Grid.of({"days": [20, 30]})
    run(made, grid, ledger)
    assert counted(run(made, grid, ledger))[0] == 2


def test_another_borrow_rate_is_another_trial_and_old_lines_pay_none(tmp_path: Path) -> None:
    ledger, free = Ledger(tmp_path), Costs(borrow_bps=0.0)
    run_grid("ma_crossover", FIRST, DATA, free, processes=1, ledger=ledger)
    # A line written before shorts paid a borrow fee records none.
    index = tmp_path / "sweeps.jsonl"
    line = json.loads(index.read_text(encoding="utf-8"))
    del line["costs"]["borrow_bps"]
    index.write_text(json.dumps(line) + "\n", encoding="utf-8")
    again = run_grid("ma_crossover", FIRST, DATA, free, processes=1, ledger=ledger)
    assert counted(again)[0] == 4
    # Long-only returns are the same at any rate, but another rate is another configuration.
    assert counted(run("ma_crossover", FIRST, ledger))[0] == 4 + 4


def test_a_sweep_reloaded_from_the_ledger_does_not_count_itself(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path)
    run("ma_crossover", FIRST, ledger)
    run("ma_crossover", SECOND, ledger)
    assert counted(ledger.load("2"))[0] == 4 + 6


def test_a_reloaded_sweep_of_a_users_own_class_gives_the_same_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger, path = Ledger(tmp_path / "ledger"), tmp_path / "own_strategy.py"
    path.write_text(SOURCE)
    # The class of the file run as a script, then the same class as another file imports it.
    script = runpy.run_path(str(path), run_name="__main__")["AboveAverage"]
    monkeypatch.syspath_prepend(tmp_path)
    imported = importlib.import_module("own_strategy").AboveAverage
    trials = run(script, Grid.of({"days": range(10, 40, 10)}), ledger)
    loaded = ledger.load("1", imported)
    assert loaded.strategy is imported
    reports = [build_report(t, DATA, "SPY", SETTINGS) for t in (trials, loaded)]
    assert reports[0].model_dump_json() == reports[1].model_dump_json()


def test_a_reloaded_sweep_without_its_class_has_its_returns_and_asks_for_it(
    tmp_path: Path,
) -> None:
    ledger = Ledger(tmp_path)
    trials = run(AboveAverage, Grid.of({"days": [10, 20, 30]}), ledger)
    loaded = ledger.load("1")
    pd.testing.assert_frame_equal(
        loaded.returns, trials.returns, check_exact=True, check_freq=False
    )
    message = "unknown strategy 'AboveAverage'; .* pass the class to load"
    with pytest.raises(ValueError, match=message):
        build_report(loaded, DATA, "SPY", SETTINGS)


def test_a_sweep_id_another_process_took_is_skipped(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path)
    (tmp_path / "1").mkdir()  # claimed by another process that has not written its line
    trials = run("ma_crossover", FIRST, ledger)
    assert trials.sweep == "2"
    stored = Trials.load(tmp_path / "2").returns
    pd.testing.assert_frame_equal(stored, trials.returns, check_exact=True, check_freq=False)
    assert run("ma_crossover", SECOND, ledger).sweep == "3"


def test_a_damaged_index_fails_before_the_grid_runs(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path)
    run("ma_crossover", FIRST, ledger)
    index = tmp_path / "sweeps.jsonl"
    line = json.dumps({"id": "2", "n_trials": 6})
    index.write_text(index.read_text() + line[:10] + "\n")  # cut short by a crash
    done: list[int] = []
    with pytest.raises(ValueError, match=r"sweeps\.jsonl, line 2"):
        run_grid(
            "ma_crossover",
            SECOND,
            DATA,
            processes=1,
            progress=lambda d, _: done.append(d),
            ledger=ledger,
        )
    assert done == []
