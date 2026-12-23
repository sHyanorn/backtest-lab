"""Holdout split and walk-forward analysis (METHODS.md Section 2)."""

import math
from collections.abc import Callable
from dataclasses import dataclass, fields
from fractions import Fraction

import numpy as np
import pandas as pd

from backtest_lab.engine.backtest import Orders, run, run_with_takeovers
from backtest_lab.engine.metrics import ANNUALIZATION, sharpe
from backtest_lab.strategies import MarketData, strategy_class, strategy_orders
from backtest_lab.validation.search import Trials
from backtest_lab.validation.selection import best_trial


def _positive_ratio(num: float, den: float) -> float | None:
    """num / den, reported only when den is positive and both are finite."""
    if not (math.isfinite(num) and math.isfinite(den)) or den <= 0:
        return None
    return num / den


@dataclass(frozen=True)
class Holdout:
    split: pd.Timestamp  # first OOS date
    trial: int  # selected on the IS rows
    is_sharpe: float  # annualized
    oos_sharpe: float  # annualized

    @property
    def retention(self) -> float | None:
        return _positive_ratio(self.oos_sharpe, self.is_sharpe)


def holdout(returns: pd.DataFrame, fraction: float, days_per_year: int = ANNUALIZATION) -> Holdout:
    """Select on the first `fraction` of the rows and evaluate on the rest."""
    n = len(returns)
    # floor(f T) for f as written in decimal: 0.7 * 90 is 62.99999... in binary floating point
    split = math.floor(Fraction(repr(fraction)) * n)
    if not (0 < fraction < 1 and 2 <= split <= n - 2):
        raise ValueError("need 0 < fraction < 1 and at least two rows on each side")
    x = returns.to_numpy(dtype=np.float64)
    trial = best_trial(x[:split])
    return Holdout(
        split=pd.Timestamp(returns.index[split]),
        trial=trial,
        is_sharpe=sharpe(x[:split, trial], days_per_year=days_per_year),
        oos_sharpe=sharpe(x[split:, trial], days_per_year=days_per_year),
    )


def window_bounds(n: int, is_len: int, oos_len: int, anchored: bool) -> list[tuple[int, int, int]]:
    """(IS start, IS end = OOS start, OOS end) row bounds, half-open; the tail is dropped."""
    if is_len < 2 or oos_len < 1:
        raise ValueError("need is_len >= 2 and oos_len >= 1")
    bounds = []
    end = is_len
    while end + oos_len <= n:
        bounds.append((0 if anchored else end - is_len, end, end + oos_len))
        end += oos_len
    return bounds


@dataclass(frozen=True)
class Window:
    is_start: pd.Timestamp
    oos_start: pd.Timestamp
    oos_end: pd.Timestamp  # last OOS date
    trial: int
    is_sharpe: float  # annualized, selected trial on the IS rows
    is_return: float  # annualized arithmetic return, A x mean
    oos_sharpe: float  # annualized, stitched OOS returns in this window


@dataclass(frozen=True)
class WalkForward:
    windows: tuple[Window, ...]
    returns: pd.Series  # stitched OOS net returns
    days_per_year: int = ANNUALIZATION

    @property
    def is_return(self) -> float:
        """Mean over windows of the selected trial's annualized IS return."""
        return float(np.mean([w.is_return for w in self.windows]))

    @property
    def oos_return(self) -> float:
        return float(self.days_per_year * self.returns.mean())

    @property
    def efficiency(self) -> float | None:
        """Walk-forward efficiency, reported only when the mean IS return is positive."""
        return _positive_ratio(self.oos_return, self.is_return)


type Bounds = list[tuple[int, int, int]]


def _walk(
    returns: pd.DataFrame,
    is_len: int,
    oos_len: int,
    anchored: bool,
    days_per_year: int,
    trade: Callable[[Bounds, list[int]], pd.Series],
) -> WalkForward:
    """Re-select on each IS window; `trade` gives the stitched OOS returns of the picks."""
    x = returns.to_numpy(dtype=np.float64)
    dates = returns.index
    bounds = window_bounds(len(x), is_len, oos_len, anchored)
    if not bounds:
        raise ValueError("sample too short for one walk-forward window")
    picks = [best_trial(x[s:e]) for s, e, _ in bounds]
    oos = trade(bounds, picks)
    first = bounds[0][1]
    windows = []
    for (s, e, end), i in zip(bounds, picks, strict=True):
        windows.append(
            Window(
                is_start=pd.Timestamp(dates[s]),
                oos_start=pd.Timestamp(dates[e]),
                oos_end=pd.Timestamp(dates[end - 1]),
                trial=i,
                is_sharpe=sharpe(x[s:e, i], days_per_year=days_per_year),
                is_return=float(days_per_year * x[s:e, i].mean()),
                oos_sharpe=sharpe(oos.iloc[e - first : end - first], days_per_year=days_per_year),
            )
        )
    return WalkForward(windows=tuple(windows), returns=oos, days_per_year=days_per_year)


def walk_forward_returns(
    returns: pd.DataFrame,
    is_len: int,
    oos_len: int,
    *,
    anchored: bool,
    days_per_year: int = ANNUALIZATION,
) -> WalkForward:
    """Re-select on each IS window and take the selection's own returns on the next OOS
    window. Without prices, the cost of a switch between settings is unknown and left out."""

    def stitch(bounds: Bounds, picks: list[int]) -> pd.Series:
        parts = zip(bounds, picks, strict=True)
        oos: pd.Series = pd.concat([returns.iloc[e:end, i] for (_, e, end), i in parts])
        return oos

    return _walk(returns, is_len, oos_len, anchored, days_per_year, stitch)


def walk_forward(
    trials: Trials,
    data: MarketData,
    is_len: int,
    oos_len: int,
    *,
    anchored: bool,
    days_per_year: int = ANNUALIZATION,
) -> WalkForward:
    """Re-select on each IS window and trade the selection on the next OOS window.

    The selected trials' target weights, and their orders' prices and distances, are
    stitched into one series and run through the engine once, so parameter switches pay
    trading costs.

    A window whose first row is empty starts while its trial holds shares (D066). If the
    window before traded another trial, it takes over at its first open the weights its own
    trial has at the close before, with their entry prices and the tickers a level keeps
    flat; if it traded the same one, it holds on.
    """

    def trade(bounds: Bounds, picks: list[int]) -> pd.Series:
        return _rerun(trials, data, bounds, picks)

    return _walk(trials.returns, is_len, oos_len, anchored, days_per_year, trade)


def _rerun(trials: Trials, data: MarketData, bounds: Bounds, picks: list[int]) -> pd.Series:
    """The OOS returns of one run of the engine that trades each window's pick."""
    dates = trials.returns.index
    price_dates = data.prices.close.index
    pos = price_dates.get_indexer(dates)
    if (pos < 1).any():
        raise ValueError("trial dates must be price dates after the first")

    cls = strategy_class(trials.strategy)
    strategies = {i: cls(**trials.params[i]) for i in set(picks)}
    weights = {i: s.weights(data).astype(np.float64) for i, s in strategies.items()}
    orders = {i: strategy_orders(s, data) or Orders() for i, s in strategies.items()}
    stated = [
        f.name
        for f in fields(Orders)
        if any(getattr(o, f.name) is not None for o in orders.values())
    ]
    for frame in (getattr(o, name) for o in orders.values() for name in stated):
        if frame is not None and not frame.index.equals(price_dates):
            raise ValueError("orders must have one row per price date")
    columns = list(dict.fromkeys(c for w in weights.values() for c in w.columns))
    targets = pd.DataFrame(np.nan, index=price_dates, columns=columns)
    stitched = {name: targets.copy() for name in stated}
    targets.iloc[pos[bounds[-1][2] - 1] :] = 0.0  # flat after the last window
    takeover = {}
    for (_, e, end), i, before in zip(bounds, picks, [None, *picks[:-1]], strict=True):
        # The return of OOS day d comes from the target set at the previous close.
        rows = pos[e:end] - 1
        empty = weights[i].isna().all(axis=1)
        frame = weights[i].reindex(columns=columns, fill_value=0.0).mask(empty, axis=0)
        targets.iloc[rows] = frame.iloc[rows].to_numpy()
        for name, values in stitched.items():
            given = getattr(orders[i], name)
            if given is not None:
                values.iloc[rows] = given.reindex(columns=columns).iloc[rows].to_numpy()
        if i != before and empty.iloc[rows[0]]:
            own = run(weights[i], data.prices, trials.costs, orders=orders[i] if stated else None)
            takeover[price_dates[rows[0]]] = own
    given_orders = Orders(**stitched) if stated else None
    result = run_with_takeovers(targets, data.prices, trials.costs, takeover, orders=given_orders)
    return result.returns.loc[dates[bounds[0][1] : bounds[-1][2]]]
