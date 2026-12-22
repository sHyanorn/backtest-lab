"""Stop-loss and take-profit at a distance from the entry price (D065)."""

from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from backtest_lab.engine import backtest
from backtest_lab.engine.backtest import Costs, Orders, Prices, Result, run, run_with_takeovers
from tests.engine.test_lookahead import _upto, _with_orders
from tests.engine.test_orders import _bits, _market, _random_case
from tests.factories import synthetic_market

ZERO = Costs(fee_bps=0.0, slippage_bps=0.0, borrow_bps=0.0)
DATES = pd.bdate_range("2024-01-02", periods=8).as_unit("us")
NAN = np.nan
FLAT = (100.0, 100.0, 100.0, 100.0)
ENTRY = (100.0, 101.0, 99.0, 100.0)  # a day that reaches neither level of an entry at 100
QUIET = (96.0, 97.0, 95.0, 96.0)


def _bars(*bars: tuple[float, ...]) -> Prices:
    """Bars of ticker A as (open, high, low, close)."""
    o, h, lo, c = (
        pd.DataFrame({"A": [b[i] for b in bars]}, index=DATES[: len(bars)]) for i in range(4)
    )
    return Prices(open=o, close=c, high=h, low=lo)


def _column(values: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"A": values}, index=DATES[: len(values)])


def _run(
    prices: Prices,
    weights: list[float],
    sl: float = 0.05,
    tp: float = 0.10,
    limit: list[float] | None = None,
    stop: list[float] | None = None,
    costs: Costs = ZERO,
) -> Result:
    """A backtest with the same stop-loss and take-profit distances on every close."""
    n = len(weights)
    orders = Orders(
        limit=None if limit is None else _column(limit),
        stop=None if stop is None else _column(stop),
        stop_loss=_column([sl] * n),
        take_profit=_column([tp] * n),
    )
    return run(_column(weights), prices, costs, orders=orders)


@pytest.mark.parametrize(
    ("bar", "price"),
    [
        ((100, 101, 94, 96), 95),  # the low reaches the stop-loss, 5% under the entry at 100
        ((100, 111, 99, 105), 110),  # the high reaches the take-profit, 10% over it
    ],
)
def test_a_long_exits_where_the_bar_reaches_a_level(
    bar: tuple[float, float, float, float], price: float
) -> None:
    result = _run(_bars(FLAT, ENTRY, bar), [1, 1, 1])
    assert result.returns.iloc[0] == 0.0
    assert result.returns.iloc[1] == pytest.approx(price / 100 - 1, rel=1e-12)
    assert list(result.weights["A"]) == [1.0, 0.0]


@pytest.mark.parametrize(
    ("bar", "price"),
    [
        ((93, 97, 92, 96), 93),  # opens under the stop-loss
        ((112, 113, 108, 109), 112),  # opens over the take-profit
    ],
)
def test_a_bar_that_opens_through_a_level_exits_at_the_open(
    bar: tuple[float, float, float, float], price: float
) -> None:
    returns = _run(_bars(FLAT, ENTRY, bar), [1, 1, 1]).returns
    assert returns.iloc[1] == pytest.approx(price / 100 - 1, rel=1e-12)


@pytest.mark.parametrize(
    ("weight", "level"),
    [(1, 1 - 0.05), (1, 1 + 0.10), (-1, 1 + 0.05), (-1, 1 - 0.10)],
)
def test_a_bar_that_touches_a_level_exactly_exits_there(weight: float, level: float) -> None:
    price = 100 * level  # the level of the entry at 100, as the engine computes it
    result = _run(_bars(FLAT, ENTRY, (100, max(101, price), min(99, price), 100)), [weight] * 3)
    assert result.weights["A"].iloc[1] == 0.0
    assert result.returns.iloc[1] == pytest.approx(weight * (price / 100 - 1), rel=1e-12)


def test_a_bar_that_reaches_both_levels_exits_at_the_stop_loss() -> None:
    returns = _run(_bars(FLAT, ENTRY, (100, 111, 94, 100)), [1, 1, 1]).returns
    assert returns.iloc[1] == pytest.approx(95 / 100 - 1, rel=1e-12)


def test_the_distance_is_measured_from_the_entry_fill() -> None:
    # A buy limit fills at 98, so the stop-loss is at 93.1: a low of 93.5 keeps the
    # position, where 5% under the signal's close or the bar's open would have sold it.
    prices = _bars(FLAT, (99, 101, 97, 100), (100, 101, 93.5, 95))
    result = _run(prices, [1, 1, 1], limit=[98, NAN, NAN])
    assert result.returns.iloc[1] == pytest.approx(95 / 100 - 1, rel=1e-12)
    assert result.weights["A"].iloc[1] == 1.0
    # A gap down fills the entry at an open of 90, so the stop-loss is at 85.5.
    result = _run(_bars(FLAT, (90, 91, 89.5, 90), (90, 91, 86, 88)), [1, 1, 1])
    assert result.returns.iloc[1] == pytest.approx(88 / 90 - 1, rel=1e-12)
    assert result.weights["A"].iloc[1] == 1.0


@pytest.mark.parametrize("limit", [None, [101.0, NAN]])  # a buy limit the open meets
def test_an_entry_at_the_open_is_checked_on_its_own_bar(limit: list[float] | None) -> None:
    result = _run(_bars(FLAT, (100, 101, 94, 96)), [1, 1], limit=limit)
    assert result.returns.iloc[0] == pytest.approx(95 / 100 - 1, rel=1e-12)
    assert result.weights["A"].iloc[0] == 0.0


def test_an_entry_inside_the_bar_is_checked_from_the_next_bar() -> None:
    # The buy limit fills at 98 and the low of 92 is under its stop-loss of 93.1, but the
    # bar does not tell whether that low came after the fill.
    prices = _bars(FLAT, (100, 101, 92, 96), (96, 97, 92, 93))
    result = _run(prices, [1, 1, 1], limit=[98, NAN, NAN])
    assert result.returns.iloc[0] == pytest.approx(96 / 98 - 1, rel=1e-12)
    assert result.weights["A"].iloc[0] == 1.0
    assert result.returns.iloc[1] == pytest.approx(93.1 / 96 - 1, rel=1e-12)
    # A buy stop fills at 102; the high of 108 passes its take-profit of 107.1.
    result = _run(_bars(FLAT, (100, 108, 99, 105)), [1, 1], stop=[102, NAN], tp=0.05)
    assert result.returns.iloc[0] == pytest.approx(105 / 102 - 1, rel=1e-12)


@pytest.mark.parametrize(
    ("bar", "price"),
    [
        ((100, 106, 99, 104), 105),  # the stop-loss, 5% over the entry
        ((100, 101, 89, 92), 90),  # the take-profit, 10% under it
        ((107, 108, 103, 104), 107),  # opens over the stop-loss
        ((100, 101, 94, 96), None),  # a long's stop-loss, not a short's
    ],
)
def test_a_short_has_its_stop_loss_above_and_its_take_profit_below(
    bar: tuple[float, float, float, float], price: float | None
) -> None:
    result = _run(_bars(FLAT, ENTRY, bar), [-1, -1, -1])
    exit_ = bar[3] if price is None else price
    assert result.returns.iloc[1] == pytest.approx(1 - exit_ / 100, rel=1e-12)
    assert result.weights["A"].iloc[1] == (-1.0 if price is None else 0.0)


@pytest.mark.parametrize(
    ("weights", "held"),
    [
        ([1, 1, 1, 0, 1, 1, 1], [1, 0, 0, 0, 1, 1]),  # a target of zero re-arms it
        ([1, 1, 1, -1, -1, -1, -1], [1, 0, 0, -1, -1, -1]),  # the other side enters
        ([1, 1, 0.5, 0.5, 0.5, 0.5, 0.5], [1, 0, 0, 0, 0, 0]),  # a new size keeps it out
    ],
)
def test_after_an_exit_the_ticker_stays_flat_until_a_target_of_zero_or_the_other_side(
    weights: list[float], held: list[float]
) -> None:
    prices = _bars(FLAT, ENTRY, (100, 101, 94, 96), QUIET, QUIET, QUIET, QUIET)
    result = _run(prices, weights)
    assert list(result.weights["A"]) == held


@pytest.mark.parametrize("weights", [[1, 0.5, 0.5], [0.5, 1, 1]])
def test_resizing_keeps_the_entry_price(weights: list[float]) -> None:
    # Entered at 100, resized at an open of 104: the stop-loss stays at 95, not 98.8.
    result = _run(_bars(FLAT, ENTRY, (104, 105, 97, 100)), weights)
    assert result.weights["A"].iloc[1] == weights[1]


def test_a_held_row_keeps_its_levels_and_an_exit_holds_until_the_next_other_target() -> None:
    # Entered at 100 and held over empty rows; the third bar reaches the stop-loss at 95. A
    # held row leaves the ticker flat, as does the target of 1 after it; a zero re-arms it.
    out = (100, 101, 94, 96)
    prices = _bars(FLAT, ENTRY, out, QUIET, QUIET, QUIET, QUIET, QUIET)
    weights = [1, NAN, NAN, 1, 0, NAN, 1, 1]
    result = _run(prices, weights, limit=[NAN, 1.0, 1.0, NAN, NAN, 1.0, NAN, NAN])
    assert list(result.weights["A"]) == [1, 0, 0, 0, 0, 0, 1]
    assert result.returns.iloc[1] == pytest.approx(95 / 100 - 1, rel=1e-12)


def test_an_order_on_a_held_row_does_not_trade() -> None:
    prices = _bars(FLAT, ENTRY, ENTRY, ENTRY)
    result = _run(prices, [1, NAN, NAN, NAN], stop=[NAN, 99.5, 101.5, NAN])
    assert list(result.weights["A"]) == [1.0, 1.0, 1.0]
    assert list(result.turnover) == [1.0, 0.0, 0.0]


@pytest.mark.parametrize("seed", range(4))
def test_holding_one_ticker_equals_repeating_its_target_of_one(seed: int) -> None:
    # A single position at weight 1 does not drift, so its repeated targets trade nothing.
    prices = synthetic_market(400, seed=seed).prices
    rng = np.random.default_rng(seed)
    blocks = np.repeat(rng.integers(0, 2, 40), 10).astype(float)
    weights = pd.DataFrame({"SPY": blocks}, index=prices.close.index)
    sl, tp = _distances(prices, seed)
    orders = Orders(stop_loss=sl, take_profit=tp)
    repeated = run(weights, prices, orders=orders)
    changes = weights["SPY"] != weights["SPY"].shift(1)
    held = run(weights.where(changes, axis=0), prices, orders=orders)
    np.testing.assert_allclose(held.returns, repeated.returns, rtol=0, atol=1e-14)
    np.testing.assert_allclose(held.weights, repeated.weights, rtol=0, atol=1e-14)
    plain = run(weights, prices)
    assert not np.allclose(plain.returns, repeated.returns)


def _taken_over(bar: tuple[float, ...], loss: float = 0.1) -> Result:
    """Long since an open at 119, then taking over after the third close from a run that is
    long since an open at 150, both holding shares, before a day with `bar`."""
    prices = _bars(
        (119, 119, 119, 119), (119, 141, 118, 140), (150, 150, 139, 140), bar, (138, 139, 137, 138)
    )
    row = prices.close.index[2]
    own = _run(prices, [0, 1, NAN, NAN, NAN], sl=loss, tp=9.0)
    distance = _column([loss] * 5)
    return run_with_takeovers(
        _column([1, NAN, NAN, 1, 1]),
        prices,
        ZERO,
        {row: own},
        orders=Orders(stop_loss=distance, limit=_column([NAN, NAN, 1e-6, NAN, NAN])),
    )


@pytest.mark.parametrize(
    ("bar", "price"),
    [
        ((140, 141, 130, 138), 135.0),  # 10% under the other run's entry at 150
        ((133, 138, 131, 137), 133.0),  # opens through it, so nothing is bought back
        ((140, 141, 136, 138), None),
    ],
)
def test_a_run_that_takes_over_keeps_the_other_runs_entry_price(
    bar: tuple[float, ...], price: float | None
) -> None:
    result = _taken_over(bar)
    assert result.returns.iloc[2] == pytest.approx((price or bar[3]) / 140 - 1, rel=1e-12)
    # After the exit the targets of 1 keep the ticker flat, as in the other run.
    assert result.weights["A"].iloc[2:].tolist() == ([1.0, 1.0] if price is None else [0.0, 0.0])


def test_a_run_that_takes_over_keeps_the_tickers_a_level_sold_flat() -> None:
    # The other run's stop-loss at 135 was reached at the third bar's open of 119.
    prices = _bars((150, 150, 150, 150), (150, 150, 140, 140), (119, 141, 118, 140), QUIET, QUIET)
    own = _run(prices, [1, NAN, NAN, 1, 1], sl=0.1, tp=9.0)
    assert own.weights["A"].tolist() == [1.0, 0.0, 0.0, 0.0]
    result = run_with_takeovers(
        _column([NAN, 1, NAN, 1, 1]),
        prices,
        ZERO,
        {prices.close.index[2]: own},
        orders=Orders(stop_loss=_column([0.1] * 5)),
    )
    assert result.weights["A"].tolist() == [0.0, 1.0, 0.0, 0.0]


@pytest.mark.parametrize("seed", range(8))
def test_a_run_that_takes_over_goes_on_as_the_other_run(seed: int) -> None:
    # Each open is the close before it and nothing is paid or earned overnight, so the
    # weights taken over are the other run's shares and every later return is the other run's.
    weights, prices, orders = level_case(seed)
    weights = weights.abs() * [1.0, -1.0, 1.0, 1.0]  # sides that never re-arm a ticker
    c = prices.close
    o = c.shift(1).fillna(c)
    assert prices.high is not None and prices.low is not None
    prices = replace(
        prices,
        open=o,
        high=prices.high.where(prices.high > o, o),
        low=prices.low.where(prices.low < o, o),
        cash_rate=0.0,
    )
    assert orders.stop_loss is not None and orders.take_profit is not None
    orders = replace(orders, stop_loss=orders.stop_loss * 3, take_profit=orders.take_profit * 3)
    rng = np.random.default_rng(seed)
    empty = pd.Series(rng.random(len(c)) < 0.8, c.index)
    before = weights.iloc[:, ::-1].set_axis(c.columns, axis=1).where(c.notna(), 0.0)
    weights, before = weights.mask(empty, axis=0), before.mask(empty, axis=0)
    own = run(weights, prices, ZERO, orders=orders, max_leverage=3.0)
    states = 0
    holds = own.at_close.reindex(c.index).abs().sum(axis=1) > 0
    for row in rng.choice(np.flatnonzero(empty & holds)[20:], 8, replace=False):
        joined = pd.concat([before.iloc[:row], weights.iloc[row:]])
        taken = {c.index[row]: own}
        result = run_with_takeovers(joined, prices, ZERO, taken, orders=orders, max_leverage=3.0)
        later = own.returns.iloc[row:]
        np.testing.assert_allclose(result.returns.iloc[row:], later, rtol=0, atol=1e-12)
        without = run(joined, prices, ZERO, orders=orders, max_leverage=3.0).returns
        states += not np.allclose(without.iloc[row:], later)
    assert states >= 3


def test_only_the_row_that_takes_over_may_exceed_the_leverage_cap() -> None:
    # The other run's short has doubled, so the row that takes it over is short 1.86 or so.
    x = pd.DataFrame({"X": [100.0, 100, 100, 130, 130, 130], "Y": 100.0}, index=DATES[:6])
    prices = Prices(open=x, close=x, high=x, low=x)
    nan = x * NAN
    short = nan.copy()
    short.iloc[0] = [-1.0, 0.0]
    own = run(short, prices, ZERO, orders=Orders())
    gross = own.at_close.abs().sum(axis=1).iloc[3]
    assert gross > 1.5
    weights = nan.copy()
    weights.iloc[0], weights.iloc[1] = [0.0, 1.0], [0.5, 0.5]
    sells = nan.copy()
    taken = {DATES[4]: own}
    result = run_with_takeovers(weights, prices, ZERO, taken, orders=Orders(limit=sells))
    assert result.weights.iloc[4].tolist() == own.at_close.iloc[3].tolist()
    sells.loc[DATES[1], "Y"] = 105.0  # not reached, so Y stays at 1 beside X at 0.5
    for later in ({}, taken):
        with pytest.raises(ValueError, match=r"gross exposure above 1\.0 on 2024-01-04"):
            run_with_takeovers(weights, prices, ZERO, later, orders=Orders(limit=sells))


def test_an_exit_leaves_the_other_tickers_at_their_targets() -> None:
    a = pd.DataFrame(
        [FLAT, ENTRY, (100, 101, 94, 96), QUIET],
        index=DATES[:4],
        columns=["open", "high", "low", "close"],
    )
    frames = {f: pd.DataFrame({"A": a[f], "B": 100.0}) for f in a.columns}
    prices = Prices(frames["open"], frames["close"], high=frames["high"], low=frames["low"])
    weights = pd.DataFrame(0.5, index=DATES[:4], columns=["A", "B"])
    distance = pd.DataFrame({"A": 0.05}, index=DATES[:4])
    result = run(weights, prices, ZERO, orders=Orders(stop_loss=distance))
    assert result.returns.iloc[1] == pytest.approx(0.5 * (95 / 100 - 1), rel=1e-12)
    assert result.weights.iloc[1:].to_numpy().tolist() == [[0.0, 0.5], [0.0, 0.5]]


def test_an_exit_pays_fees_and_slippage_on_its_notional_at_its_price() -> None:
    costs = Costs(fee_bps=1.0, slippage_bps=5.0, borrow_bps=0.0)
    rate = costs.rate
    result = _run(_bars(FLAT, (100, 101, 94, 96)), [1, 1], costs=costs)
    # The entry pays on the open's value, the exit on the position's value at 95.
    assert result.returns.iloc[0] == pytest.approx(0.95 * (1 - rate) ** 2 - 1, rel=1e-12)
    assert result.gross_returns.iloc[0] == pytest.approx(0.95 - 1, rel=1e-12)
    assert result.costs.iloc[0] == pytest.approx(rate + (1 - rate) * rate * 0.95, rel=1e-12)
    assert result.turnover.iloc[0] == pytest.approx(1 + 0.95 * (1 - rate), rel=1e-12)


def test_the_opens_trade_comes_first_then_the_levels_then_an_order_inside_the_bar() -> None:
    # A target of zero sells at the open, before the low reaches the stop-loss.
    result = _run(_bars(FLAT, ENTRY, (100, 101, 94, 96)), [1, 0, 0])
    assert result.returns.iloc[1] == 0.0
    # A sell limit at 104 halves the position only if the stop-loss is not reached first.
    prices = _bars(FLAT, ENTRY, (100, 105, 94, 100))
    result = _run(prices, [1, 0.5, 0.5], limit=[NAN, 104, NAN])
    assert result.returns.iloc[1] == pytest.approx(95 / 100 - 1, rel=1e-12)
    assert result.weights["A"].iloc[1] == 0.0
    prices = _bars(FLAT, ENTRY, (100, 105, 96, 100))
    result = _run(prices, [1, 0.5, 0.5], limit=[NAN, 104, NAN])
    assert result.weights["A"].iloc[1] == 0.5


@pytest.mark.parametrize("field", ["stop_loss", "take_profit"])
@pytest.mark.parametrize("value", [0.0, -0.05])
def test_distances_must_be_above_zero(field: str, value: float) -> None:
    prices = _bars(FLAT, ENTRY)
    orders = Orders(**{field: _column([value, NAN])})
    with pytest.raises(ValueError, match="stop-loss and take-profit distances must be above 0"):
        run(_column([1, 1]), prices, ZERO, orders=orders)


@pytest.mark.parametrize("missing", ["high", "low"])
def test_levels_need_high_and_low_prices(missing: str) -> None:
    prices = _bars(FLAT, ENTRY, ENTRY)
    without = Prices(open=prices.open, close=prices.close)
    with pytest.raises(ValueError, match="high and low"):
        _run(without, [1, 1, 1])
    # A day a position is held without its high or low is refused, though it reaches no level.
    frame = getattr(prices, missing).copy()
    frame.iloc[2] = NAN
    orders = Orders(stop_loss=_column([0.05] * 3))
    lacking = "stop-loss or take-profit in A on 2024-01-04 without high and low prices"
    with pytest.raises(ValueError, match=lacking):
        run(_column([1, 1, 1]), replace(prices, **{missing: frame}), ZERO, orders=orders)


def _distances(prices: Prices, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stop-loss and take-profit distances of 0.2% to 3%, a quarter of them missing."""
    rng = np.random.default_rng(seed)
    shape = prices.close.shape

    def distance() -> pd.DataFrame:
        d = pd.DataFrame(rng.uniform(0.002, 0.03, shape), index=prices.close.index)
        return d.where(rng.random(shape) > 0.25).set_axis(prices.close.columns, axis=1)

    return distance(), distance()


def simulate(
    weights: pd.DataFrame,
    prices: Prices,
    orders: Orders,
    cost_rate: float = 0.0,
    borrow_bps: float = 0.0,
    trades: list[list[Any]] | None = None,
) -> np.ndarray:
    """Reference: shares and cash. At each open a position whose open is through its stop-
    loss or take-profit, a distance from the price its opening trade filled at, is sold
    there. A ticker that a level sold stays flat while its targets keep the side it had.
    The others trade to the previous close's target of the open's value at the price where
    their orders fill, or keep their shares. A position held from the open is then sold at
    its stop-loss, else at its take-profit, if the bar reaches either, and an order inside
    the bar then does not fill. Fees and slippage are paid on the notional at each price.
    `trades` receives [ticker, side, entry day, entry price, exit day, exit price, reason,
    profit] of each trade as it ends, the profit being the cash it brought in and took."""
    assert prices.high is not None and prices.low is not None
    o, h, lo, c = (
        np.nan_to_num(f.to_numpy()) for f in (prices.open, prices.high, prices.low, prices.close)
    )
    assert orders.limit is not None and orders.stop is not None
    assert orders.stop_loss is not None and orders.take_profit is not None
    limit, stop = orders.limit.to_numpy(), orders.stop.to_numpy()
    sl, tp = orders.stop_loss.to_numpy(), orders.take_profit.to_numpy()
    w = weights.fillna(0.0).to_numpy()
    rate = np.broadcast_to(np.asarray(prices.cash_rate, dtype=np.float64), len(o))
    k = o.shape[1]
    shares, entry, out = np.zeros(k), np.full(k, np.nan), np.zeros(k)
    cash, value = 1.0, 1.0
    returns = []
    opened_on, flow = np.zeros(k, dtype=int), np.zeros(k)
    log = [] if trades is None else trades

    def end(t: int, j: int, price: float, reason: str) -> None:
        log.append(
            [j, np.sign(shares[j]), opened_on[j], entry[j], t, price, reason, float(flow[j])]
        )

    def levels(t: int, j: int, side: float, price: float) -> tuple[float, float]:
        """The lower and the upper level on day t of a position on `side` entered at
        `price`."""
        if side > 0:
            return price * (1 - sl[t - 1, j]), price * (1 + tp[t - 1, j])
        return price * (1 - tp[t - 1, j]), price * (1 + sl[t - 1, j])

    def at_market(t: int, j: int, side: float) -> bool:
        """Whether a trade on `side` fills at the open of day t."""
        lim, stp = limit[t - 1, j], stop[t - 1, j]
        market = side == 0 or (np.isnan(lim) and np.isnan(stp))
        return bool(market or side * o[t, j] <= side * lim or side * o[t, j] >= side * stp)

    for t in range(1, len(o)):
        held = shares * c[t - 1]
        idle = value - np.abs(held).sum()
        fee = borrow_bps / 1e4 / 252 * np.maximum(-held, 0.0).sum()
        cash += rate[t - 1] * idle - fee
        flow -= borrow_bps / 1e4 / 252 * np.maximum(-held, 0.0)
        at_open = cash + shares @ o[t]

        traded = 0.0
        base = held / value
        for j in range(k):
            down, up = levels(t, j, np.sign(shares[j]), entry[j])
            if shares[j] != 0 and (o[t, j] <= down or o[t, j] >= up):
                traded += abs(shares[j] * o[t, j])
                cash += shares[j] * o[t, j]
                flow[j] += shares[j] * o[t, j] - cost_rate * abs(shares[j] * o[t, j])
                lost = o[t, j] <= down if shares[j] > 0 else o[t, j] >= up
                # The target's own sale at the open comes before the level's.
                closes = w[t - 1, j] * shares[j] <= 0 and at_market(t, j, -np.sign(shares[j]))
                end(t, j, o[t, j], "signal" if closes else "stop" if lost else "target")
                out[j], shares[j], entry[j], base[j] = np.sign(shares[j]), 0.0, np.nan, 0.0
        goal = w[t - 1].copy()
        for j in range(k):
            if out[j] != 0 and goal[j] * out[j] > 0:
                goal[j] = 0.0
            else:
                out[j] = 0.0
        fills, exits = np.full(k, np.nan), np.full(k, np.nan)
        for j in range(k):
            side = np.sign(goal[j] - base[j])
            lim, stp = limit[t - 1, j], stop[t - 1, j]
            if at_market(t, j, side):
                fills[j] = o[t, j]
            elif (h[t, j] >= stp) if side > 0 else (lo[t, j] <= stp):
                fills[j] = stp
            elif (lo[t, j] <= lim) if side > 0 else (h[t, j] >= lim):
                fills[j] = lim
            # The position held from the open, and the price its levels are measured from
            if fills[j] == o[t, j]:
                pos = goal[j]
                same = np.sign(goal[j]) == np.sign(shares[j]) and shares[j] != 0
                price = entry[j] if same else o[t, j]
            else:
                pos, price = shares[j], entry[j]
            if pos != 0:
                down, up = levels(t, j, np.sign(pos), price)
                if lo[t, j] <= down if pos > 0 else h[t, j] >= up:
                    exits[j] = down if pos > 0 else up
                elif h[t, j] >= up if pos > 0 else lo[t, j] <= down:
                    exits[j] = up if pos > 0 else down
                if not np.isnan(exits[j]) and fills[j] != o[t, j]:
                    fills[j] = np.nan
        filled = ~np.isnan(fills)
        p = np.where(filled, fills, 1.0)
        traded += np.where(filled, np.abs(goal * at_open - shares * p), 0.0).sum()
        cost = cost_rate * traded
        with np.errstate(divide="ignore", invalid="ignore"):
            new = np.where(goal != 0, goal * (at_open - cost) / p, 0.0)
        new = np.where(filled, new, shares)
        for j in range(k):
            opened = new[j] != 0 and (shares[j] == 0 or np.sign(new[j]) != np.sign(shares[j]))
            if shares[j] != 0 and (opened or new[j] == 0):  # closed or turned
                flow[j] += shares[j] * p[j] - cost_rate * abs(shares[j] * p[j])
                end(t, j, p[j], "signal")
            elif filled[j] and not opened:
                flow[j] += (shares[j] - new[j]) * p[j]
                flow[j] -= cost_rate * abs(goal[j] * at_open - shares[j] * p[j])
            if opened:
                entry[j], opened_on[j] = fills[j], t
                flow[j] = -new[j] * p[j] - cost_rate * abs(goal[j] * at_open)
            elif new[j] == 0:
                entry[j] = np.nan
        cash += ((shares - new) * p).sum() - cost
        shares = new
        for j in range(k):
            if not np.isnan(exits[j]) and shares[j] != 0:
                proceeds = shares[j] * exits[j]
                cash += proceeds - cost_rate * abs(proceeds)
                flow[j] += proceeds - cost_rate * abs(proceeds)
                lost = exits[j] < o[t, j] if shares[j] > 0 else exits[j] > o[t, j]
                end(t, j, exits[j], "stop" if lost else "target")
                out[j], shares[j], entry[j] = np.sign(shares[j]), 0.0, np.nan
        new_value = cash + shares @ c[t]
        returns.append(new_value / value - 1)
        value = new_value
    for j in np.flatnonzero(shares).tolist():
        flow[j] += shares[j] * c[-1, j]
        end(len(o) - 1, j, c[-1, j], "end of data")
    return np.array(returns)


def level_case(seed: int) -> tuple[pd.DataFrame, Prices, Orders]:
    """Targets held a while, with interest on cash, limits and stops around each close and
    distances."""
    weights, prices = _market(seed=seed)
    rng = np.random.default_rng(seed + 100)
    renewed = np.broadcast_to(rng.random((len(weights), 1)) > 0.5, weights.shape)
    weights = weights.where(renewed).ffill().fillna(0.0)  # targets held a while

    def around() -> pd.DataFrame:
        price = prices.close * np.exp(rng.normal(0, 0.01, prices.close.shape))
        return price.where(rng.random(prices.close.shape) > 2 / 3)

    sl, tp = _distances(prices, seed)
    orders = Orders(limit=around(), stop=around(), stop_loss=sl, take_profit=tp)
    return weights, replace(prices, cash_rate=0.0002), orders


@pytest.mark.parametrize("seed", range(6))
def test_levels_match_share_simulation(seed: int) -> None:
    weights, prices, orders = level_case(seed)
    result = run(weights, prices, Costs(borrow_bps=300.0), orders=orders, max_leverage=2.0)
    expected = simulate(weights, prices, orders, Costs().rate, 300.0)
    assert result.returns.to_numpy() == pytest.approx(expected, rel=1e-9, abs=1e-12)
    # Levels sell positions and keep tickers flat while their targets are not.
    plain = replace(orders, stop_loss=None, take_profit=None)
    without = run(weights, prices, Costs(borrow_bps=300.0), orders=plain, max_leverage=2.0)
    targets = weights.shift(1).iloc[1:].to_numpy() != 0
    flat = [((r.weights.to_numpy() == 0) & targets).mean() for r in (result, without)]
    assert flat[0] > flat[1] + 0.1


@pytest.mark.parametrize("cut", [10, 47, 80, 118])
def test_changing_todays_distances_or_later_bars_does_not_change_today(cut: int) -> None:
    weights, prices, orders = _with_orders(seed=cut)
    sl, tp = _distances(prices, cut)
    orders = replace(orders, stop_loss=sl, take_profit=tp)
    t = weights.index[cut]
    changed = replace(orders, stop_loss=sl.copy(), take_profit=tp.copy())
    assert changed.stop_loss is not None and changed.take_profit is not None
    changed.stop_loss.loc[t:] *= 0.5
    changed.take_profit.loc[t:] = np.nan
    assert prices.high is not None and prices.low is not None
    later = prices.close.index > t
    moved = replace(prices, high=prices.high * 1.0, low=prices.low * 1.0)
    assert moved.high is not None and moved.low is not None
    moved.high.loc[later] *= 1.05
    moved.low.loc[later] *= 0.95
    a = run(weights, prices, orders=orders, max_leverage=3.0)
    for other in (
        run(weights, prices, orders=changed, max_leverage=3.0),
        run(weights, moved, orders=orders, max_leverage=3.0),
    ):
        pd.testing.assert_frame_equal(_upto(a, t), _upto(other, t))
        assert not a.returns.equals(other.returns)


def _bracket_case(seed: int) -> tuple[pd.DataFrame, Prices, Costs, float, Orders]:
    weights, prices, costs, lev, orders = _random_case(seed)
    sl, tp = _distances(prices, seed + 1000)
    return weights, prices, costs, lev, replace(orders, stop_loss=sl, take_profit=tp)


def _step_every_day(monkeypatch: pytest.MonkeyPatch) -> None:
    market_days = backtest._market_days

    def every_day_stepped(*args: Any) -> tuple[np.ndarray, ...]:
        *values, other = market_days(*args)
        other[1:] = True
        return (*values, other)

    monkeypatch.setattr(backtest, "_market_days", every_day_stepped)


def test_market_days_give_the_bits_of_stepping_through_every_day(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cases = [_bracket_case(seed) for seed in range(400)]
    fast = [_bits(*case) for case in cases]
    _step_every_day(monkeypatch)
    for i, (case, bits) in enumerate(zip(cases, fast, strict=True)):
        assert _bits(*case) == bits, f"case {i}"
    # Levels change most cases, so the cases test the days they act on.
    plain = [_bits(*_random_case(seed)) for seed in range(400)]
    assert sum(f != p for f, p in zip(fast, plain, strict=True)) > 200


def _held_case(seed: int) -> tuple[pd.DataFrame, Prices, Costs, float, Orders]:
    """A case with orders, and distances every other time, that holds over most rows."""
    weights, prices, costs, lev, orders = (_random_case if seed % 2 else _bracket_case)(seed)
    empty = np.random.default_rng(seed).random(len(weights)) < (0.3 if seed % 4 < 2 else 0.9)
    return weights.mask(pd.Series(empty, weights.index), axis=0), prices, costs, lev, orders


def test_held_rows_give_the_bits_of_stepping_through_every_day(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cases = [_held_case(seed) for seed in range(400)]
    fast = [_bits(*case) for case in cases]
    _step_every_day(monkeypatch)
    for i, (case, bits) in enumerate(zip(cases, fast, strict=True)):
        assert _bits(*case) == bits, f"case {i}"


def _flip_through_a_level(seed: int) -> tuple[pd.DataFrame, Prices, Costs, float, Orders]:
    """A trades every day; B, after it, enters long at 100 and on the next day flips short
    at an open under its stop-loss of 95."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(0.05, 0.5, 2)
    b = [rng.uniform(0.3, 1 - a[0]), -rng.uniform(0.3, 1 - a[1])]
    close = 100 * (1 + rng.normal(0, 0.01, 2))
    gap = rng.uniform(88, 94.9)
    bars = {
        "A": [FLAT, (100, 101, 99, close[0]), (close[0], close[0] + 1, close[0] - 1, close[1])],
        "B": [FLAT, (100, 100.5, 99.5, 100), (gap, gap * 1.01, gap * 0.99, gap)],
    }
    o, h, lo, c = (
        pd.DataFrame({k: [bar[i] for bar in v] for k, v in bars.items()}, index=DATES[:3])
        for i in range(4)
    )
    weights = pd.DataFrame({"A": [a[0], a[1], a[1]], "B": [b[0], b[1], b[1]]}, index=DATES[:3])
    distance = pd.DataFrame(0.05, index=DATES[:3], columns=["A", "B"])
    costs = Costs() if seed % 2 else ZERO
    orders = Orders(stop_loss=distance, take_profit=distance * 10)
    return weights, Prices(open=o, close=c, high=h, low=lo), costs, 1.0, orders


def test_a_flip_at_an_open_through_the_old_level_gives_the_bits_of_stepping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The target's trade at the open sells the old side as a market day does (D061).
    cases = [_flip_through_a_level(seed) for seed in range(40)]
    fast = [_bits(*case) for case in cases]
    assert all(not isinstance(bits, str) for bits in fast)
    _step_every_day(monkeypatch)
    for i, (case, bits) in enumerate(zip(cases, fast, strict=True)):
        assert _bits(*case) == bits, f"case {i}"
