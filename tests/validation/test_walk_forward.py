import itertools
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from backtest_lab.engine.backtest import Costs, Orders, Prices, run
from backtest_lab.engine.metrics import ANNUALIZATION, sharpe
from backtest_lab.strategies import MarketData
from backtest_lab.validation.search import Grid, run_grid
from backtest_lab.validation.selection import best_trial
from backtest_lab.validation.walk_forward import (
    WalkForward,
    holdout,
    walk_forward,
    window_bounds,
)
from tests.factories import synthetic_market
from tests.validation.test_search import DipBuyer, StopLossBuyer


def _matrix(t: int, n: int, seed: int) -> pd.DataFrame:
    x = 0.01 * np.random.default_rng(seed).standard_normal((t, n))
    return pd.DataFrame(x, index=pd.bdate_range("2000-01-03", periods=t))


def _tied_except(row: int, trial: int, t: int, n: int) -> npt.NDArray[np.float64]:
    """Identical columns, so selection ties go to trial 0, except a small gain for `trial`
    on `row`. The row's common return is 0, below the positive mean, so the gain raises
    that trial's Sharpe on any rows that include `row`."""
    base = 0.0005 + 0.01 * np.random.default_rng(0).standard_normal(t)
    base[row] = 0.0
    x = np.tile(base[:, None], (1, n))
    x[row, trial] = 0.001
    return x


# Holdout (Section 2.1)


def test_holdout_boundaries() -> None:
    x = _matrix(10, 3, seed=0)
    assert holdout(x, 0.7).split == x.index[7]


@pytest.mark.parametrize(("t", "first_oos"), [(90, 63), (170, 119), (8247, 5772)])
def test_holdout_split_is_exact(t: int, first_oos: int) -> None:
    x = _matrix(t, 3, seed=0)
    assert holdout(x, 0.7).split == x.index[first_oos]  # floor(0.7 t) in exact arithmetic


def test_holdout_selection_ignores_even_the_first_oos_row() -> None:
    x = pd.DataFrame(_tied_except(row=350, trial=3, t=500, n=5))
    assert holdout(x, 0.7).trial == 0  # IS rows [0, 350) tie
    assert best_trial(x.iloc[:351]) == 3  # one OOS row would change the choice


def test_holdout_sharpe_ratios_use_only_their_own_rows() -> None:
    x = _matrix(100, 3, seed=1)
    result = holdout(x, 0.7)
    assert result.split == x.index[70]
    assert result.is_sharpe == sharpe(x.iloc[:70, result.trial])
    assert result.oos_sharpe == sharpe(x.iloc[70:, result.trial])


def test_holdout_finds_a_planted_edge() -> None:
    x = _matrix(1000, 20, seed=3)
    x[7] += 0.002
    result = holdout(x, 0.7)
    assert result.trial == 7
    assert result.oos_sharpe > 0
    assert result.retention is not None and result.retention > 0


def test_holdout_of_noise_is_within_two_standard_errors() -> None:
    n_oos = 300
    se = np.sqrt(ANNUALIZATION / n_oos)
    within = [abs(holdout(_matrix(1000, 50, seed), 0.7).oos_sharpe) < 2 * se for seed in range(20)]
    assert sum(within) >= 17


def test_holdout_retention_needs_positive_is_sharpe() -> None:
    x = _matrix(100, 2, seed=4) - 0.01
    assert holdout(x, 0.7).retention is None


# Walk-forward (Section 2.2)


def test_window_bounds_rolling_and_anchored() -> None:
    assert window_bounds(10, 4, 2, anchored=False) == [(0, 4, 6), (2, 6, 8), (4, 8, 10)]
    assert window_bounds(10, 4, 2, anchored=True) == [(0, 4, 6), (0, 6, 8), (0, 8, 10)]
    assert window_bounds(11, 4, 2, anchored=False)[-1] == (4, 8, 10)  # tail dropped


@pytest.mark.parametrize(("n", "is_len", "oos_len"), [(100, 30, 7), (57, 10, 10), (500, 252, 21)])
@pytest.mark.parametrize("anchored", [False, True])
def test_window_invariants(n: int, is_len: int, oos_len: int, anchored: bool) -> None:
    bounds = window_bounds(n, is_len, oos_len, anchored)
    for (_, _, end), (_, start, _) in itertools.pairwise(bounds):
        assert end == start  # OOS windows are contiguous and disjoint
    for s, e, end in bounds:
        assert s < e < end <= n
        assert e - s == (e if anchored else is_len)


@pytest.mark.parametrize("cash", [False, True])
def test_fixed_parameters_reproduce_the_trial_after_entry(cash: bool) -> None:
    data = synthetic_market(n=600, seed=5)
    if cash:  # the walk-forward series earns the rate as the trials do
        dates = data.prices.close.index
        rates = pd.Series(np.linspace(1e-4, 3e-4, len(dates)), index=dates, name="R")
        data = MarketData(replace(data.prices, cash_rate=rates))
    trials = run_grid("ma_crossover", Grid.of({"fast": [5], "slow": [20]}), data, processes=1)
    result = walk_forward(trials, data, is_len=200, oos_len=100, anchored=False)
    assert len(result.windows) == 3
    expected = trials.returns[0].loc[result.returns.index]
    # The first OOS day enters from cash; afterwards no parameter ever changes.
    np.testing.assert_allclose(result.returns.iloc[1:], expected.iloc[1:], rtol=0, atol=1e-15)


def test_stitched_series_pays_the_trials_costs() -> None:
    data = synthetic_market(n=600, seed=5)
    costs = Costs(fee_bps=20.0, slippage_bps=30.0)
    grid = Grid.of({"fast": [5], "slow": [20]})
    trials = run_grid("ma_crossover", grid, data, costs, processes=1)
    result = walk_forward(trials, data, is_len=200, oos_len=100, anchored=False)
    expected = trials.returns[0].loc[result.returns.index]
    np.testing.assert_allclose(result.returns.iloc[1:], expected.iloc[1:], rtol=0, atol=1e-15)


@pytest.mark.parametrize("cls", [DipBuyer, StopLossBuyer])
def test_stitched_series_fills_at_the_trials_order_prices(cls: type[DipBuyer]) -> None:
    data = synthetic_market(n=600, seed=5)
    trials = run_grid(cls, Grid.of({"days": [20], "dip": [0.005]}), data, processes=1)
    result = walk_forward(trials, data, is_len=200, oos_len=100, anchored=False)
    strategy = cls(days=20, dip=0.005)
    # The OOS days' targets, set at the closes before them; the others are flat.
    dates = data.prices.close.index
    rows = dates.get_indexer(result.returns.index) - 1
    oos_rows = pd.Series(dates).isin(dates[rows]).to_numpy()
    targets = strategy.weights(data).where(oos_rows[:, None])
    expected = run(targets, data.prices, trials.costs, orders=strategy.orders(data))
    oos = expected.returns.loc[result.returns.index]
    np.testing.assert_array_equal(result.returns.to_numpy(), oos.to_numpy())
    at_open = run(targets, data.prices, trials.costs).returns.loc[result.returns.index]
    assert not np.array_equal(oos.to_numpy(), at_open.to_numpy())
    # Without stop-loss and take-profit distances, StopLossBuyer is DipBuyer.
    limits = replace(strategy.orders(data), stop_loss=None, take_profit=None)
    plain = run(targets, data.prices, trials.costs, orders=limits).returns
    assert np.array_equal(oos.to_numpy(), plain.loc[oos.index].to_numpy()) == (cls is DipBuyer)


def test_each_fold_trades_the_distances_of_its_own_trial(monkeypatch: pytest.MonkeyPatch) -> None:
    data = synthetic_market(n=600, seed=5)
    grid = Grid.of({"days": [20], "dip": [0.005], "loss": [0.01, 0.03]})
    trials = run_grid(StopLossBuyer, grid, data, processes=1)
    picks = itertools.cycle([0, 1])
    monkeypatch.setattr("backtest_lab.validation.walk_forward.best_trial", lambda x: next(picks))
    stitched: dict[str, Orders | None] = {}

    def spy(targets: pd.DataFrame, prices: Prices, costs: Costs, **given: Any) -> Any:
        stitched["orders"] = given["orders"]
        return run(targets, prices, costs, **given)

    monkeypatch.setattr("backtest_lab.validation.walk_forward.run", spy)
    result = walk_forward(trials, data, is_len=200, oos_len=100, anchored=False)
    assert [w.trial for w in result.windows] == [0, 1, 0]
    orders = stitched["orders"]
    assert orders is not None and orders.stop_loss is not None and orders.take_profit is not None
    dates = data.prices.close.index
    used = np.zeros(len(dates), dtype=bool)
    for window in result.windows:
        # The OOS days' distances, set at the closes before them, are the window's trial's.
        rows = dates.get_indexer(trials.returns.loc[window.oos_start : window.oos_end].index) - 1
        used[rows] = True
        own = StopLossBuyer(loss=float(trials.params[window.trial]["loss"])).orders(data)
        assert own.stop_loss is not None and own.take_profit is not None
        assert orders.stop_loss.iloc[rows].equals(own.stop_loss.iloc[rows])
        assert orders.take_profit.iloc[rows].equals(own.take_profit.iloc[rows])
    assert orders.stop_loss[~used].isna().all().all()


def test_anchored_windows_start_at_the_first_row() -> None:
    data = synthetic_market(n=900, tickers=("A", "B"), seed=6)
    grid = Grid.of({"ticker": ["A", "B"], "fast": [5, 10], "slow": [20, 40]})
    trials = run_grid("ma_crossover", grid, data, processes=1)
    result = walk_forward(trials, data, is_len=200, oos_len=100, anchored=True)
    assert len(result.windows) > 1
    assert all(w.is_start == trials.returns.index[0] for w in result.windows)


def _shift_prices_after(data: MarketData, row: int, seed: int) -> MarketData:
    shock = np.ones(data.prices.close.shape)
    shock[row:] = np.exp(np.random.default_rng(seed).normal(0, 0.05, shock[row:].shape))
    close = data.prices.close * shock
    open_ = data.prices.open * shock
    return MarketData(prices=Prices(open=open_, close=close))


def test_walk_forward_has_no_look_ahead() -> None:
    data = synthetic_market(n=900, tickers=("A", "B"), seed=6)
    grid = Grid.of({"ticker": ["A", "B"], "fast": [5, 10], "slow": [20, 40]})
    base_trials = run_grid("ma_crossover", grid, data, processes=1)
    base = walk_forward(base_trials, data, is_len=200, oos_len=100, anchored=False)
    k = 2
    last = base.windows[k].oos_end
    row = int(data.prices.close.index.searchsorted(last)) + 1
    changed_data = _shift_prices_after(data, row, seed=7)
    changed = walk_forward(
        run_grid("ma_crossover", grid, changed_data, processes=1),
        changed_data,
        200,
        100,
        anchored=False,
    )
    assert [w.trial for w in changed.windows[: k + 1]] == [w.trial for w in base.windows[: k + 1]]
    pd.testing.assert_series_equal(changed.returns.loc[:last], base.returns.loc[:last])
    assert not changed.returns.loc[last:].iloc[1:].equals(base.returns.loc[last:].iloc[1:])


def test_walk_forward_selection_ignores_its_own_oos_rows() -> None:
    data = synthetic_market(n=900, tickers=("A", "B"), seed=6)
    grid = Grid.of({"ticker": ["A", "B"], "fast": [5, 10], "slow": [20, 40]})
    trials = run_grid("ma_crossover", grid, data, processes=1)
    k = 2
    first_oos = window_bounds(len(trials.returns), 200, 100, anchored=False)[k][1]
    x = _tied_except(row=first_oos, trial=5, t=len(trials.returns), n=len(grid))
    rigged = replace(trials, returns=pd.DataFrame(x, index=trials.returns.index))
    picks = [w.trial for w in walk_forward(rigged, data, 200, 100, anchored=False).windows]
    assert picks[: k + 1] == [0] * (k + 1)
    assert picks[k + 1] == 5  # the next IS window contains the row


def test_stitched_returns_follow_each_windows_pick() -> None:
    # Away from the entry and from switches between picks, the stitched series holds
    # the selected trial's positions, so each OOS day earns that trial's own return.
    data = synthetic_market(n=900, tickers=("A", "B"), seed=6)
    grid = Grid.of({"ticker": ["A", "B"], "fast": [5, 10], "slow": [20, 40]})
    trials = run_grid("ma_crossover", grid, data, processes=1)
    result = walk_forward(trials, data, is_len=200, oos_len=100, anchored=False)
    picks = [w.trial for w in result.windows]
    assert len(set(picks)) > 1
    pairs = itertools.pairwise(result.windows)
    entries = [result.windows[0].oos_start] + [b.oos_start for a, b in pairs if a.trial != b.trial]
    for w in result.windows:
        days = result.returns.loc[w.oos_start : w.oos_end].index.difference(entries)
        np.testing.assert_allclose(
            result.returns.loc[days], trials.returns[w.trial].loc[days], rtol=0, atol=1e-15
        )


@dataclass(frozen=True)
class Monthly:
    """Long `ticker` and short the first ticker at half the capital each, or the other way
    round, set on the first close of every `every`-th month and held in between."""

    ticker: str = "B"
    every: int = 1
    side: float = 1.0
    loss: float = 0.0  # a stop-loss distance; 0 for none

    @property
    def warmup(self) -> int:
        return 0

    def weights(self, data: MarketData) -> pd.DataFrame:
        close = data.prices.close
        month = pd.DatetimeIndex(close.index).to_period("M").astype("int64")
        due = (month != np.roll(month, 1)) & (month % self.every == 0)
        due[0] = True
        first = close.columns[0]
        targets = pd.DataFrame({first: -0.5 * self.side, self.ticker: 0.5 * self.side}, close.index)
        return targets.where(pd.Series(due, close.index), axis=0)

    def orders(self, data: MarketData) -> Orders:
        """The distance, and a limit and a stop that every open meets, on every row."""
        if not self.loss:
            return Orders()
        met = data.prices.close * 0 + np.inf
        return Orders(limit=met, stop=met, stop_loss=met.clip(upper=self.loss))


def _fold_picks(
    monkeypatch: pytest.MonkeyPatch, data: MarketData, costs: Costs, order: list[int], loss: float
) -> tuple[WalkForward, list[Monthly], dict[str, Any]]:
    """A walk-forward over `Monthly` whose windows pick the settings in `order`, the setting
    of each window, and the frames run through the engine at the end."""
    grid = Grid.of({"ticker": ["B", "C"], "every": [1, 3], "side": [-1.0, 1.0]}, {"loss": loss})
    trials = run_grid(Monthly, grid, data, costs, processes=1)
    picks = iter(order)
    monkeypatch.setattr("backtest_lab.validation.walk_forward.best_trial", lambda x: next(picks))
    last: dict[str, Any] = {}

    def spy(targets: pd.DataFrame, prices: Prices, costs: Costs, **given: Any) -> Any:
        last.update(given, targets=targets)
        return run(targets, prices, costs, **given)

    monkeypatch.setattr("backtest_lab.validation.walk_forward.run", spy)
    result = walk_forward(trials, data, is_len=250, oos_len=125, anchored=False)
    settings: list[Any] = [Monthly(**trials.params[w.trial]) for w in result.windows]  # type: ignore[arg-type]
    return result, settings, last


def test_a_fold_earns_the_returns_of_the_positions_its_setting_holds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = synthetic_market(n=900, tickers=("A", "B", "C"), seed=9).with_cash_rate(0.0001)
    costs = Costs(fee_bps=0.0, slippage_bps=0.0, borrow_bps={"A": 300.0, "B": 25.0, "C": 900.0})
    order = [0, 7, 7, 2, 5]
    result, settings, _ = _fold_picks(monkeypatch, data, costs, order, loss=0.0)
    dates = data.prices.close.index
    for w, setting, before in zip(result.windows, settings, [None, *order[:-1]], strict=True):
        weights = setting.weights(data)
        # No fold starts on a rebalance: each would keep the positions of the one before.
        assert weights.loc[dates < w.oos_start].iloc[-1].isna().all()
        own = run(weights, data.prices, costs).returns.loc[w.oos_start : w.oos_end]
        # The day a setting takes over, the last one's positions earn the overnight leg, and
        # its weights at the close are traded at the open, off by one night's drift.
        kept = w.trial == before
        days = own.index[0 if kept else 1 :]
        moved = np.abs(result.returns.loc[days] - own.loc[days]).max()
        assert moved < 0.02 * own.abs().max(), w


def test_a_fold_that_takes_over_trades_at_the_open_to_its_settings_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = synthetic_market(n=900, tickers=("A", "B", "C"), seed=9)
    result, settings, last = _fold_picks(monkeypatch, data, Costs(), [0, 7, 7, 2, 5], loss=0.03)
    dates = data.prices.close.index
    flat = 0
    for i, (w, setting) in enumerate(zip(result.windows, settings, strict=True)):
        rows = dates.get_indexer(result.returns.loc[w.oos_start : w.oos_end].index) - 1
        own = setting.weights(data).reindex(columns=last["targets"].columns)
        empty = setting.weights(data).isna().all(axis=1)
        own = own.fillna(0.0).mask(empty, axis=0)
        orders = setting.orders(data)
        assert orders.limit is not None and orders.stop is not None
        limits, stops = (f[own.columns].copy() for f in (orders.limit, orders.stop))
        if i != 2:  # the third window keeps the setting of the second, so it holds on
            alone = run(setting.weights(data), data.prices, Costs(), orders=orders)
            own.iloc[rows[0]] = alone.at_close.loc[dates[rows[0]], own.columns]
            limits.iloc[rows[0]] = stops.iloc[rows[0]] = np.nan
            flat += int((own.iloc[rows[0]] == 0).sum()) - 1  # beside the ticker it never holds
        pd.testing.assert_frame_equal(last["targets"].iloc[rows], own.iloc[rows])
        pd.testing.assert_frame_equal(last["orders"].limit.iloc[rows], limits.iloc[rows])
        pd.testing.assert_frame_equal(last["orders"].stop.iloc[rows], stops.iloc[rows])
    assert flat > 0  # a stop-loss had sold a position of a setting before its fold
    assert last["max_leverage"] > 1  # and the drift of a short had passed the cap


def test_a_fold_that_keeps_its_setting_trades_nothing_at_its_start() -> None:
    data = synthetic_market(n=900, tickers=("A", "B"), seed=9)
    costs = Costs(fee_bps=50.0)
    grid = Grid.of({"ticker": ["B"]}, {"loss": 0.03})
    trials = run_grid(Monthly, grid, data, costs, processes=1)
    result = walk_forward(trials, data, is_len=250, oos_len=125, anchored=False)
    one = walk_forward(trials, data, is_len=250, oos_len=625, anchored=False)
    assert (len(result.windows), len(one.windows)) == (5, 1)
    np.testing.assert_array_equal(result.returns, one.returns)


@dataclass(frozen=True)
class Leaver:
    """Long SPY for 420 closes, then flat."""

    size: float = 1.0
    warmup: int = 0

    def weights(self, data: MarketData) -> pd.DataFrame:
        dates = data.prices.close.index
        return pd.DataFrame({"SPY": np.where(np.arange(len(dates)) < 420, self.size, 0.0)}, dates)


def test_no_position_is_held_after_the_last_window() -> None:
    # The last window ends on day 400 and prices on day 440, after the trials have sold.
    p = synthetic_market(n=450, seed=5).prices
    listed = pd.Series(np.arange(450) < 440, p.close.index)
    data = MarketData(
        Prices(open=p.open.where(listed, axis=0), close=p.close.where(listed, axis=0))
    )
    trials = run_grid(Leaver, Grid.of({"size": [0.5, 1.0]}), data, processes=1)
    result = walk_forward(trials, data, is_len=200, oos_len=100, anchored=False)
    assert result.windows[-1].oos_end == p.close.index[400]


def test_walk_forward_finds_a_planted_edge() -> None:
    tickers = ("A", "B", "C", "D")
    data = synthetic_market(n=1500, tickers=tickers, seed=8, drift=(0.0, 0.0, 0.0, 0.002))
    grid = Grid.of({"ticker": list(tickers), "lookback": [20, 60]}, {"allow_short": False})
    trials = run_grid("momentum", grid, data, processes=1)
    result = walk_forward(trials, data, is_len=250, oos_len=125, anchored=False)
    picks = [trials.params[w.trial]["ticker"] for w in result.windows]
    assert picks.count("D") > len(picks) / 2
    assert result.returns.mean() > 0
    assert result.efficiency is not None and result.efficiency > 0


def test_walk_forward_of_noise_is_within_two_standard_errors() -> None:
    grid = Grid.of({"fast": [5, 10, 20], "slow": [40, 60]}, {"allow_short": True})
    within = []
    for seed in range(10):
        data = synthetic_market(n=1200, seed=seed)
        result = walk_forward(
            run_grid("ma_crossover", grid, data, processes=1), data, 250, 125, anchored=False
        )
        oos = result.returns
        se = np.sqrt(ANNUALIZATION / len(oos))
        within.append(abs(np.sqrt(ANNUALIZATION) * oos.mean() / oos.std()) < 2 * se)
    assert sum(within) >= 8


def test_walk_forward_needs_one_window() -> None:
    data = synthetic_market(n=100)
    trials = run_grid("ma_crossover", Grid.of({"fast": [5], "slow": [20]}), data, processes=1)
    with pytest.raises(ValueError, match="too short"):
        walk_forward(trials, data, is_len=60, oos_len=30, anchored=False)
