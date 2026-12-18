"""The sweeps of one study, so that a report counts every trial run on the same data
(METHODS.md Section 5, D048, D055)."""

import dataclasses
import hashlib
import inspect
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from backtest_lab.engine.backtest import Costs
from backtest_lab.strategies import STRATEGIES, StrategyRef, strategy_name
from backtest_lab.validation.search import Param, Trials

INDEX_FILE = "sweeps.jsonl"

type Configuration = tuple[str, object, tuple[tuple[str, Param], ...], Costs, float | str]


@dataclass(frozen=True)
class Sweep:
    """A sweep a ledger holds: its trials, or None once its results were deleted."""

    id: str
    n_trials: int
    trials: Trials | None
    # "" for a registered strategy, the hash of a class's source, or, when the source could
    # not be read, a new object that equals no other code, so the sweep matches no other
    code: object = ""


@dataclass(frozen=True)
class OtherSweeps:
    """What a report counts besides its own trials: the trial returns of the other sweeps
    on the same data, and the id and number of trials of each whose results were deleted."""

    counted: tuple[tuple[str, pd.DataFrame], ...] = ()
    deleted: tuple[tuple[str, int], ...] = ()


def configurations(trials: Trials, code: object = "") -> list[Configuration]:
    """Each trial's strategy, code, parameters, costs and cash rate. A registered
    strategy's parameters have their defaults filled in; a class's are as given."""
    name = strategy_name(trials.strategy)
    cls = STRATEGIES.get(name) if code == "" else None
    if cls is None:
        given = [tuple(sorted(p.items())) for p in trials.params]
    else:
        assert dataclasses.is_dataclass(cls)
        fields = dataclasses.fields(cls)
        given = [tuple((f.name, p.get(f.name, f.default)) for f in fields) for p in trials.params]
    return [(name, code, p, trials.costs, trials.cash_rate) for p in given]


def same_data(trials: Trials, code: object, sweeps: Iterable[Sweep], min_days: int) -> OtherSweeps:
    """The other sweeps a report on `trials` counts, taken in order: those whose
    configurations are not counted yet, when their trials share at least `min_days` dates
    with this sweep's and with those already counted, and those whose results are gone."""
    seen, dates = set(configurations(trials, code)), trials.returns.index
    counted: list[tuple[str, pd.DataFrame]] = []
    deleted: list[tuple[str, int]] = []
    for sweep in sweeps:
        if sweep.trials is None:
            deleted.append((sweep.id, sweep.n_trials))
            continue
        keys = configurations(sweep.trials, sweep.code)
        new = [i for i, key in enumerate(keys) if key not in seen]
        shared = dates.intersection(sweep.trials.returns.index)
        if new and len(shared) >= min_days:
            dates = shared
            counted.append((sweep.id, sweep.trials.returns.iloc[:, new]))
            seen.update(keys[i] for i in new)
    return OtherSweeps(tuple(counted), tuple(deleted))


def _code(strategy: StrategyRef) -> str | None:
    """The code of a strategy (Sweep.code), or None when a class's source cannot be read,
    as for a class defined in a notebook."""
    if isinstance(strategy, str):
        return ""
    try:
        source = inspect.getsource(strategy)
    except (OSError, TypeError):
        return None
    return hashlib.sha256(source.encode()).hexdigest()


@dataclass(frozen=True)
class Ledger:
    """The sweeps of one study in a directory: each sweep's trials in `<id>/`, as
    `Trials.save` writes them, and one line per sweep in `sweeps.jsonl`, which stays when
    the sweep's directory is deleted. A report on trials recorded here counts every other
    sweep it holds (D055)."""

    root: Path

    def record(self, trials: Trials) -> str:
        """Save `trials` as the next sweep and return its id."""
        sweep = str(len(self._index()) + 1)
        (self.root / sweep).mkdir(parents=True)
        trials.save(self.root / sweep)
        line = {"id": sweep, "n_trials": len(trials.grid), "code": _code(trials.strategy)}
        with (self.root / INDEX_FILE).open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(line) + "\n")
        return sweep

    def others(self, trials: Trials, min_days: int) -> OtherSweeps:
        """The other sweeps a report on `trials`, recorded here, counts, oldest first."""
        sweeps = {s.id: s for s in self._index()}
        own = sweeps.pop(trials.sweep, None)
        # Without its line, as when the ledger was deleted, the trials match no other sweep.
        code = object() if own is None else own.code
        return same_data(trials, code, map(self._load, sweeps.values()), min_days)

    def _index(self) -> list[Sweep]:
        """Every sweep recorded, oldest first, without its trials."""
        path = self.root / INDEX_FILE
        lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
        sweeps = []
        for line in map(json.loads, lines):
            code = object() if line["code"] is None else line["code"]
            sweeps.append(Sweep(line["id"], line["n_trials"], None, code))
        return sweeps

    def _load(self, sweep: Sweep) -> Sweep:
        directory = self.root / sweep.id
        if not directory.exists():
            return sweep
        return dataclasses.replace(sweep, trials=Trials.load(directory))
