"""The sweeps of one study, so that a report counts every trial run on the same data
(METHODS.md Section 5, D048, D055)."""

import dataclasses
import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backtest_lab.engine.backtest import Costs
from backtest_lab.strategies import STRATEGIES, Strategy, StrategyRef
from backtest_lab.validation.search import Grid, Param, Params, Trials, recorded_costs

INDEX_FILE = "sweeps.jsonl"
_REGISTERED = {cls: name for name, cls in STRATEGIES.items()}

type Configuration = tuple[str, tuple[tuple[str, Param], ...], Costs, float | str]


def identity(strategy: StrategyRef) -> str:
    """A registered strategy's registry name, given by name or by class, or the
    qualified name of a class outside the registry."""
    if isinstance(strategy, str):
        return strategy
    return _REGISTERED.get(strategy, strategy.__qualname__)


def full_params(strategy: StrategyRef, params: Params) -> Params:
    """`params` with the strategy's defaults filled in, as the API does; a name outside
    the registry, as stored trials of a class have, is taken as complete."""
    cls = STRATEGIES.get(strategy) if isinstance(strategy, str) else strategy
    if cls is None:
        return dict(params)
    assert dataclasses.is_dataclass(cls)
    fields = dataclasses.fields(cls)
    defaults = {f.name: f.default for f in fields if f.default is not dataclasses.MISSING}
    return defaults | params


def configurations(
    strategy: StrategyRef, grid: Grid, costs: Costs, cash_rate: float | str
) -> list[Configuration]:
    """Each trial's strategy, full parameters, costs and cash rate."""
    name = identity(strategy)
    return [
        (name, tuple(sorted(full_params(strategy, p).items())), costs, cash_rate)
        for p in grid.params()
    ]


def _full_grid(strategy: StrategyRef, grid: Grid) -> Grid:
    """`grid` with every parameter that is not an axis fixed, defaults included."""
    fixed = full_params(strategy, dict(grid.fixed))
    return dataclasses.replace(
        grid, fixed=tuple((k, v) for k, v in fixed.items() if k not in grid.names)
    )


@dataclass(frozen=True)
class Sweep:
    """A sweep a ledger holds: its trials' configurations, the dates of its sample or
    bounds that contain them, and its returns, or None once its results were deleted."""

    id: str
    configurations: list[Configuration]
    first: pd.Timestamp | None
    last: pd.Timestamp | None
    returns: pd.DataFrame | None


@dataclass(frozen=True)
class OtherSweeps:
    """What a report counts besides its own trials, and what it does not:

    - `counted`: the id and trial returns of each other sweep on the same data
    - `short`: the id, new trials and shared days of each sweep that shares too few days
    - `deleted`: the id and the trials not otherwise counted of each sweep whose results
      were deleted, when its dates overlap enough to have counted
    """

    counted: tuple[tuple[str, pd.DataFrame], ...] = ()
    short: tuple[tuple[str, int, int], ...] = ()
    deleted: tuple[tuple[str, int], ...] = ()


def _repeats(column: pd.Series, earlier: Iterable[pd.Series]) -> bool:
    """Whether `column` has the bit-identical returns of an earlier trial on the dates
    they share."""
    for other in earlier:
        dates = column.index.intersection(other.index)
        if len(dates) and np.array_equal(column.loc[dates], other.loc[dates]):
            return True
    return False


def same_data(
    own: list[Configuration], returns: pd.DataFrame, sweeps: Iterable[Sweep], min_days: int
) -> OtherSweeps:
    """The other sweeps a report on trials with configurations `own` and `returns` counts,
    taken in order. A trial is one already counted when its configuration is the same and
    its returns are bit-identical on the dates they share; any other trial is new. A sweep
    with new trials counts when its trials share at least `min_days` dates with these and
    with those already counted."""
    seen: dict[Configuration, list[pd.Series]] = {}
    for i, key in enumerate(own):
        seen.setdefault(key, []).append(returns[i])
    dates = returns.index
    counted: list[tuple[str, pd.DataFrame]] = []
    short: list[tuple[str, int, int]] = []
    deleted: list[tuple[str, int]] = []
    for sweep in sweeps:
        if sweep.returns is None:
            unseen = sum(key not in seen for key in sweep.configurations)
            lo, hi = sweep.first or dates[0], sweep.last or dates[-1]
            if unseen and ((dates >= lo) & (dates <= hi)).sum() >= min_days:
                deleted.append((sweep.id, unseen))
            continue
        keys, other = sweep.configurations, sweep.returns
        new = [i for i, key in enumerate(keys) if not _repeats(other[i], seen.get(key, ()))]
        shared = dates.intersection(other.index)
        if new and len(shared) >= min_days:
            dates = shared
            counted.append((sweep.id, other.iloc[:, new]))
            for i in new:
                seen.setdefault(keys[i], []).append(other[i])
        elif new and len(shared):
            short.append((sweep.id, len(new), len(shared)))
    return OtherSweeps(tuple(counted), tuple(short), tuple(deleted))


@dataclass(frozen=True)
class Ledger:
    """The sweeps of one study in a directory: each sweep's trials in `<id>/`, as
    `Trials.save` writes them, and one line per sweep in `sweeps.jsonl` with its
    configuration and dates, which stays when the sweep's directory is deleted. A report
    on trials recorded here counts every other sweep it holds (D055)."""

    root: Path

    def check(self) -> None:
        """Read the index, so that a grid does not run before a ledger it cannot be
        recorded in fails."""
        self._index()

    def record(self, trials: Trials) -> str:
        """Save `trials` as a new sweep and return its id: the first number after the
        sweeps recorded whose directory no other process has taken."""
        n = len(self._index())
        while True:
            n += 1
            try:
                (self.root / str(n)).mkdir(parents=True)
                break
            except FileExistsError:
                continue
        sweep = str(n)
        trials.save(self.root / sweep)
        line = {
            "id": sweep,
            "strategy": identity(trials.strategy),
            "grid": _full_grid(trials.strategy, trials.grid).to_json(),
            "costs": dataclasses.asdict(trials.costs),
            "cash_rate": trials.cash_rate,
            "start": f"{trials.returns.index[0]:%Y-%m-%d}",
            "end": f"{trials.returns.index[-1]:%Y-%m-%d}",
        }
        with (self.root / INDEX_FILE).open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(line) + "\n")
        return sweep

    def load(self, sweep: str, strategy: Callable[..., Strategy] | None = None) -> Trials:
        """The trials of a recorded sweep, set so that a report on them counts the other
        sweeps here and not this one twice. A report on a class outside the registry needs
        it as `strategy` (`Trials.load`)."""
        trials = Trials.load(self.root / sweep, strategy)
        return dataclasses.replace(trials, ledger=self, sweep=sweep)

    def others(self, trials: Trials, min_days: int) -> OtherSweeps:
        """The other sweeps a report on `trials`, recorded here, counts, oldest first."""
        sweeps = {s.id: s for s in self._index()}
        own = sweeps.pop(trials.sweep, None)
        if own is None:  # its line is gone, as when the ledger was deleted
            keys = configurations(trials.strategy, trials.grid, trials.costs, trials.cash_rate)
        else:
            keys = own.configurations
        return same_data(keys, trials.returns, map(self._load, sweeps.values()), min_days)

    def _index(self) -> list[Sweep]:
        """Every sweep recorded, oldest first, without its returns. A line that cannot be
        read raises an error that names the file and the line."""
        path = self.root / INDEX_FILE
        if not path.exists():
            return []
        sweeps = []
        for number, text in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            try:
                sweeps.append(_sweep(json.loads(text)))
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{path}, line {number}: {exc}") from None
        return sweeps

    def _load(self, sweep: Sweep) -> Sweep:
        directory = self.root / sweep.id
        if not directory.exists():
            return sweep
        return dataclasses.replace(sweep, returns=Trials.load(directory).returns)


def _sweep(line: Mapping[str, Any]) -> Sweep:
    """A sweep as its line in the index describes it."""
    grid = Grid.from_json(line["grid"])
    keys = configurations(line["strategy"], grid, recorded_costs(line["costs"]), line["cash_rate"])
    first, last = pd.Timestamp(line["start"]), pd.Timestamp(line["end"])
    return Sweep(str(line["id"]), keys, first, last, None)
