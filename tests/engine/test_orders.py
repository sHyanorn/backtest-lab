"""Limit and stop orders: a price on a target that fills it inside the next bar (D057)."""

import sys
from collections.abc import Mapping
from dataclasses import replace
from types import FrameType
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

from backtest_lab.engine import backtest
from backtest_lab.engine.backtest import Costs, Orders, Prices, run
from tests.factories import synthetic_market

ZERO = Costs(fee_bps=0.0, slippage_bps=0.0, borrow_bps=0.0)
DATES = pd.bdate_range("2024-01-02", periods=3).as_unit("us")
NAN = np.nan
FLAT = (100.0, 100.0, 100.0, 100.0)


def _bars(*bars: tuple[float, float, float, float]) -> Prices:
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
    limit: list[float] | None = None,
    stop: list[float] | None = None,
    costs: Costs = ZERO,
) -> pd.Series:
    orders = Orders(
        limit=None if limit is None else _column(limit),
        stop=None if stop is None else _column(stop),
    )
    return run(_column(weights), prices, costs, orders=orders).returns


@pytest.mark.parametrize(
    ("side", "kind", "bar", "price"),
    [
        ("buy", "limit", (99, 101, 98, 100), 98),  # the low touches the limit
        ("buy", "stop", (102, 105, 101, 104), 105),  # the high touches the stop
        ("sell", "limit", (100, 105, 99, 104), 105),  # the high touches the limit
        ("sell", "stop", (97, 98, 95, 96), 95),  # the low touches the stop
    ],
)
def test_an_order_fills_at_its_price_when_the_bar_only_touches_it(
    side: str, kind: str, bar: tuple[float, float, float, float], price: float
) -> None:
    # A buy goes from cash to the bar's close; a sell, from a long held since a close of 100.
    buy = side == "buy"
    prices = _bars(FLAT, bar) if buy else _bars(FLAT, (100, 101, 99, 100), bar)
    weights: list[float] = [1, 1] if buy else [1, 0, 0]
    column = [price, NAN] if buy else [NAN, price, NAN]
    limit, stop = (column, None) if kind == "limit" else (None, column)
    returns = _run(prices, weights, limit=limit, stop=stop)
    expected = bar[3] / price - 1 if buy else price / 100 - 1
    assert returns.iloc[-1] == pytest.approx(expected, rel=1e-12)


def test_a_limit_buy_fills_at_the_open_when_the_bar_opens_below_it() -> None:
    returns = _run(_bars(FLAT, (96, 99, 95, 97)), [1, 1], limit=[98, NAN])
    assert returns.iloc[0] == pytest.approx(97 / 96 - 1, rel=1e-12)


def test_a_limit_never_reached_leaves_the_position_and_pays_nothing() -> None:
    prices = _bars(FLAT, (99, 101, 98.5, 100))
    result = run(_column([1, 1]), prices, Costs(), orders=Orders(limit=_column([98, NAN])))
    assert result.returns.iloc[0] == 0.0
    assert result.turnover.iloc[0] == 0.0
    assert result.weights["A"].iloc[0] == 0.0


def test_an_order_lives_one_day() -> None:
    # The limit at 98 from the first close expires unfilled; the second close states 90,
    # so the low of 95 on the third day fills nothing.
    prices = _bars(FLAT, (99, 101, 98.5, 100), (97, 99, 95, 96))
    returns = _run(prices, [1, 1, 1], limit=[98, 90, NAN])
    assert list(returns) == [0.0, 0.0]


def test_a_sell_limit_fills_at_the_limit_or_at_a_higher_open() -> None:
    held = (100, 101, 99, 100)
    returns = _run(_bars(FLAT, held, (100, 106, 99, 104)), [1, 0, 0], limit=[NAN, 105, NAN])
    assert returns.iloc[1] == pytest.approx(105 / 100 - 1, rel=1e-12)
    returns = _run(_bars(FLAT, held, (107, 108, 103, 104)), [1, 0, 0], limit=[NAN, 105, NAN])
    assert returns.iloc[1] == pytest.approx(107 / 100 - 1, rel=1e-12)


def test_a_sell_stop_fills_at_the_stop_or_at_a_lower_open() -> None:
    held = (100, 101, 99, 100)
    returns = _run(_bars(FLAT, held, (97, 98, 94, 96)), [1, 0, 0], stop=[NAN, 95, NAN])
    assert returns.iloc[1] == pytest.approx(95 / 100 - 1, rel=1e-12)
    returns = _run(_bars(FLAT, held, (93, 97, 92, 96)), [1, 0, 0], stop=[NAN, 95, NAN])
    assert returns.iloc[1] == pytest.approx(93 / 100 - 1, rel=1e-12)
    # Not reached: the position is kept and earns the day.
    returns = _run(_bars(FLAT, held, (97, 98, 96, 96)), [1, 0, 0], stop=[NAN, 95, NAN])
    assert returns.iloc[1] == pytest.approx(96 / 100 - 1, rel=1e-12)


def test_a_buy_stop_fills_at_the_stop_or_at_a_higher_open() -> None:
    returns = _run(_bars(FLAT, (102, 106, 101, 104)), [1, 1], stop=[105, NAN])
    assert returns.iloc[0] == pytest.approx(104 / 105 - 1, rel=1e-12)
    returns = _run(_bars(FLAT, (107, 108, 103, 104)), [1, 1], stop=[105, NAN])
    assert returns.iloc[0] == pytest.approx(104 / 107 - 1, rel=1e-12)


@pytest.mark.parametrize(
    ("bar", "fill"),
    [
        ((100, 106, 94, 100), 95),  # both reached: the stop first
        ((106, 107, 99, 100), 106),  # opens through the limit
        ((94, 101, 93, 100), 94),  # opens through the stop
        ((100, 106, 96, 100), 105),  # only the limit reached
        ((100, 104, 94.5, 100), 95),  # only the stop reached
    ],
)
def test_a_limit_and_a_stop_on_one_target_are_a_bracket(
    bar: tuple[float, float, float, float], fill: float
) -> None:
    prices = _bars(FLAT, (100, 101, 99, 100), bar)
    returns = _run(prices, [1, 0, 0], limit=[NAN, 105, NAN], stop=[NAN, 95, NAN])
    assert returns.iloc[1] == pytest.approx(fill / 100 - 1, rel=1e-12)


def test_fees_and_slippage_are_paid_on_the_notional_at_the_fill_price() -> None:
    costs = Costs(fee_bps=1.0, slippage_bps=5.0, borrow_bps=0.0)
    # From cash to 1 at a limit of 98: the traded notional is the open's value.
    result = run(
        _column([1, 1]),
        _bars(FLAT, (99, 101, 98, 100)),
        costs,
        orders=Orders(limit=_column([98, NAN])),
    )
    assert result.turnover.iloc[0] == pytest.approx(1.0)
    assert result.returns.iloc[0] == pytest.approx((1 - 6e-4) * 100 / 98 - 1, rel=1e-12)
    assert result.gross_returns.iloc[0] == pytest.approx(100 / 98 - 1, rel=1e-12)
    # From 1 to 0.5 at a sell limit of 105: the whole position is worth 1.05 of the open's
    # value at the fill, so 0.55 is sold.
    prices = _bars(FLAT, (100, 101, 99, 100), (100, 106, 99, 104))
    result = run(
        _column([1, 0.5, 0.5]), prices, costs, orders=Orders(limit=_column([NAN, 105, NAN]))
    )
    cost = 0.55 * costs.rate
    assert result.turnover.iloc[1] == pytest.approx(0.55, rel=1e-12)
    assert result.costs.iloc[1] == pytest.approx(cost, rel=1e-12)
    expected = 1.05 - cost - 0.5 * (1 - cost) * (1 - 104 / 105)
    assert result.returns.iloc[1] == pytest.approx(expected - 1, rel=1e-12)
    assert result.weights["A"].iloc[1] == 0.5


def test_a_short_entered_by_a_stop_pays_the_borrow_fee_from_that_night() -> None:
    prices = _bars(FLAT, (100, 101, 94, 96), (96, 97, 95, 96))
    result = run(
        _column([-1, -1, -1]),
        prices,
        Costs(fee_bps=0.0, slippage_bps=0.0),
        orders=Orders(stop=_column([95, NAN, NAN])),
    )
    r = 96 / 95 - 1
    assert result.returns.iloc[0] == pytest.approx(-r, rel=1e-12)
    assert result.borrow.iloc[0] == 0.0
    value = (1 + r) / (1 - r)  # the short's value at that close
    assert result.borrow.iloc[1] == pytest.approx(25 / 1e4 / 252 * value, rel=1e-12)


def test_orders_need_high_and_low_prices() -> None:
    prices = _bars(FLAT, (99, 101, 98, 100))
    orders = Orders(limit=_column([98, NAN]))
    without = Prices(open=prices.open, close=prices.close)
    with pytest.raises(ValueError, match="high and low"):
        run(_column([1, 1]), without, ZERO, orders=orders)
    with pytest.raises(ValueError, match="high and low"):
        run(
            _column([1, 1]), Prices.from_returns(prices.close.pct_change().fillna(0)), orders=orders
        )
    assert prices.high is not None
    high = prices.high.copy()
    high.loc[DATES[1]] = NAN
    gap = replace(prices, high=high)
    with pytest.raises(ValueError, match="order in A on 2024-01-03 without high and low"):
        run(_column([1, 1]), gap, ZERO, orders=orders)


def test_orders_must_have_one_row_per_price_date() -> None:
    prices = _bars(FLAT, (99, 101, 98, 100))
    with pytest.raises(ValueError, match="one row per price date"):
        run(_column([1, 1]), prices, orders=Orders(limit=_column([98])))
    with pytest.raises(ValueError, match="no prices for"):
        run(
            _column([1, 1]),
            prices,
            orders=Orders(stop=_column([98, NAN]).rename(columns={"A": "Z"})),
        )


def _market(seed: int, n: int = 300) -> tuple[pd.DataFrame, Prices]:
    """Random bars of four tickers, one listing on day 50, and weights long and short."""
    k = 4
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n).as_unit("us")
    close = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (n, k)), axis=0)), index=dates)
    open_ = close.shift(1) * np.exp(rng.normal(0, 0.005, (n, k)))
    open_.iloc[0] = close.iloc[0]
    high = open_.where(open_ > close, close) * np.exp(np.abs(rng.normal(0, 0.006, (n, k))))
    low = open_.where(open_ < close, close) * np.exp(-np.abs(rng.normal(0, 0.006, (n, k))))
    for frame in (open_, high, low, close):
        frame.iloc[:50, 3] = np.nan  # ticker 3 lists on day 50
    raw = rng.normal(0, 1, (n, k))
    raw[:50, 3] = 0.0
    zero = rng.random((n, k)) < 0.3
    zero[:, 0] = False
    raw[zero] = 0.0
    weights = pd.DataFrame(raw / np.abs(raw).sum(axis=1, keepdims=True), index=dates)
    return weights, Prices(open=open_, close=close, high=high, low=low)


def _random_orders(prices: Prices, seed: int) -> Orders:
    """Limits and stops around each close, a third of them missing."""
    rng = np.random.default_rng(seed)
    shape = prices.close.shape

    def around() -> pd.DataFrame:
        price = prices.close * np.exp(rng.normal(0, 0.01, shape))
        return price.where(rng.random(shape) > 1 / 3)

    return Orders(limit=around(), stop=around())


def simulate(
    weights: pd.DataFrame,
    prices: Prices,
    orders: Orders,
    cost_rate: float = 0.0,
    borrow_bps: float | np.ndarray = 0.0,
) -> np.ndarray:
    """Reference: shares and cash. At each day's open a ticker trades to the previous
    close's target of the open's value, at the price where its order fills, or keeps its
    shares; fees and slippage are paid on the notional traded at that price. `borrow_bps`
    is one yearly rate or one per ticker."""
    assert prices.high is not None and prices.low is not None
    o, h, lo, c = (
        np.nan_to_num(f.to_numpy()) for f in (prices.open, prices.high, prices.low, prices.close)
    )
    assert orders.limit is not None and orders.stop is not None
    limit, stop = orders.limit.to_numpy(), orders.stop.to_numpy()
    w = weights.fillna(0.0).to_numpy()
    rate = np.broadcast_to(np.asarray(prices.cash_rate, dtype=np.float64), len(o))
    shares = np.zeros(o.shape[1])
    cash, value = 1.0, 1.0
    out = []
    for t in range(1, len(o)):
        held = shares * c[t - 1]
        idle = value - np.abs(held).sum()
        fee = (np.maximum(-held, 0.0) * borrow_bps / 1e4 / 252).sum()
        cash += rate[t - 1] * idle - fee
        at_open = cash + shares @ o[t]
        fills = []
        for j in range(o.shape[1]):
            side = np.sign(w[t - 1, j] - held[j] / value)
            lim, stp = limit[t - 1, j], stop[t - 1, j]
            market = side == 0 or (np.isnan(lim) and np.isnan(stp))
            if market or side * o[t, j] <= side * lim or side * o[t, j] >= side * stp:
                fills.append(o[t, j])
            elif (h[t, j] >= stp) if side > 0 else (lo[t, j] <= stp):
                fills.append(stp)
            elif (lo[t, j] <= lim) if side > 0 else (h[t, j] >= lim):
                fills.append(lim)
            else:
                fills.append(np.nan)
        price = np.array(fills)
        filled = ~np.isnan(price)
        p = np.where(filled, price, 1.0)
        traded = np.where(filled, np.abs(w[t - 1] * at_open - shares * p), 0.0).sum()
        cost = cost_rate * traded
        with np.errstate(divide="ignore", invalid="ignore"):
            new = np.where(w[t - 1] != 0, w[t - 1] * (at_open - cost) / p, 0.0)
        new = np.where(filled, new, shares)
        cash += ((shares - new) * p).sum() - cost
        shares = new
        new_value = cash + shares @ c[t]
        out.append(new_value / value - 1)
        value = new_value
    return np.array(out)


def test_orders_match_share_simulation() -> None:
    weights, prices = _market(seed=0)
    orders = _random_orders(prices, seed=1)
    free = Costs(fee_bps=0.0, slippage_bps=0.0, borrow_bps=0.0)
    expected = simulate(weights, prices, orders)
    # An order that does not fill keeps its position beside those that do, which can take
    # gross exposure above 1.
    result = run(weights, prices, free, orders=orders, max_leverage=2.0)
    assert result.returns.to_numpy() == pytest.approx(expected, rel=1e-9, abs=1e-12)
    earning = replace(prices, cash_rate=0.0003)
    result = run(0.6 * weights, earning, Costs(borrow_bps=3000.0), orders=orders, max_leverage=2.0)
    expected = simulate(0.6 * weights, earning, orders, Costs().rate, 3000.0)
    assert result.returns.to_numpy() == pytest.approx(expected, rel=1e-9, abs=1e-12)
    # Some targets are not reached because their orders do not fill.
    targets = 0.6 * weights.shift(1).iloc[1:].fillna(0.0)
    missed = ~np.isclose(result.weights, targets, rtol=0, atol=1e-12)
    assert 0.05 < missed.mean() < 0.5


def test_each_ticker_pays_its_own_borrow_rate_with_orders() -> None:
    weights, prices = _market(seed=5)
    prices = replace(prices, cash_rate=0.0002)
    every = _random_orders(prices, seed=6)
    assert every.limit is not None and every.stop is not None
    # Orders on every tenth day, so some days are stepped and the others are market days
    tenth = np.broadcast_to(np.arange(len(weights))[:, None] % 10 == 0, weights.shape)
    orders = Orders(limit=every.limit.where(tenth), stop=every.stop.where(tenth))
    rates = {0: 25.0, 1: 3000.0, 2: 800.0, 3: 100.0}
    costs = Costs(borrow_bps=cast(Mapping[str, float], rates))  # the market's names are numbers
    result = run(weights, prices, costs, orders=orders, max_leverage=2.0)
    expected = simulate(weights, prices, orders, costs.rate, np.array(list(rates.values())))
    assert result.returns.to_numpy() == pytest.approx(expected, rel=1e-9, abs=1e-12)


def test_orders_that_fill_at_the_open_give_the_market_result() -> None:
    weights, prices = _market(seed=2)
    prices = replace(prices, cash_rate=0.0002)
    market = run(weights, prices)
    inf = pd.DataFrame(np.inf, index=weights.index, columns=weights.columns)
    nan = inf * np.nan
    # A limit and a stop at +inf: a buy's open is below the limit and a sell's is below
    # the stop, so every trade fills at the open.
    for orders in (Orders(limit=inf, stop=inf), Orders(limit=nan), Orders()):
        result = run(weights, prices, orders=orders)
        for field in ("returns", "gross_returns", "turnover", "costs", "borrow"):
            np.testing.assert_allclose(
                getattr(result, field), getattr(market, field), rtol=1e-12, atol=1e-15
            )
        np.testing.assert_allclose(result.weights, market.weights, rtol=1e-12, atol=1e-15)
        assert result.start == market.start


def test_orders_on_warmup_rows_are_ignored() -> None:
    weights, prices = _market(seed=3)
    weights.iloc[:20] = np.nan
    orders = _random_orders(prices, seed=4)
    assert orders.limit is not None and orders.stop is not None
    plain = run(weights, prices, orders=orders, max_leverage=2.0)
    early = Orders(limit=orders.limit.copy(), stop=orders.stop.copy())
    assert early.limit is not None and early.stop is not None
    early.limit.iloc[:20] = 1e-6
    early.stop.iloc[:20] = 1e6
    later = run(weights, prices, orders=early, max_leverage=2.0)
    pd.testing.assert_series_equal(plain.returns, later.returns)


def test_ruin_stops_a_backtest_with_orders() -> None:
    prices = _bars(FLAT, (100, 101, 99, 100), (100, 260, 99, 250))
    # The buy stop that would close the short is not reached.
    returns = _run(prices, [-1, 0, 0], stop=[NAN, 300, NAN])
    assert list(returns) == [0.0, -1.0]


def test_from_raw_adjusts_high_and_low_like_the_open() -> None:
    raw = pd.DataFrame({"A": [10.0, 20.0]}, index=DATES[:2])
    prices = Prices.from_raw(raw, raw, raw / 2, high=raw * 1.1, low=raw * 0.9)
    assert prices.high is not None and prices.low is not None
    pd.testing.assert_frame_equal(prices.high, raw * 1.1 / 2)
    pd.testing.assert_frame_equal(prices.low, raw * 0.9 / 2)
    assert Prices.from_raw(raw, raw, raw).high is None


def test_a_kept_position_beside_filled_targets_may_not_exceed_the_leverage_cap() -> None:
    # A rotation from A to B whose sell stop in A is not reached would hold both.
    bars = [[100.0, 50.0], [100.0, 50.0], [99.0, 51.0]]
    frame = pd.DataFrame(bars, index=DATES, columns=["A", "B"])
    prices = Prices(open=frame, close=frame, high=frame * 1.01, low=frame * 0.99)
    weights = pd.DataFrame([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], index=DATES, columns=["A", "B"])
    stop = pd.DataFrame(NAN, index=DATES, columns=["A"])
    stop.loc[DATES[1], "A"] = 90.0
    with pytest.raises(ValueError, match=r"gross exposure above 1\.0 on 2024-01-04"):
        run(weights, prices, ZERO, orders=Orders(stop=stop))
    # Filled, the rotation runs.
    stop.loc[DATES[1], "A"] = 99.5
    assert run(weights, prices, ZERO, orders=Orders(stop=stop)).weights.iloc[1].tolist() == [0, 1]


def test_a_target_without_an_open_is_refused_as_without_orders() -> None:
    prices = _bars(FLAT, (NAN, NAN, NAN, NAN))
    with pytest.raises(ValueError, match="position in A on 2024-01-03 without intraday prices"):
        run(_column([1, 1]), prices, ZERO)
    with pytest.raises(ValueError, match="position in A on 2024-01-03 without intraday prices"):
        run(_column([1, 1]), prices, ZERO, orders=Orders())


def _lines_run(days: int) -> int:
    """Lines of the engine's code run by a backtest of `days` days, long from day 5, whose
    one order, a buy limit far below the entry day's bar, does not fill."""
    prices = synthetic_market(days, seed=3).prices
    close = prices.close
    weights = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    weights.iloc[5:] = 1.0
    limit = (close * 0.5).where(pd.Series(close.index == close.index[5], close.index), axis=0)
    lines = 0

    def trace(frame: FrameType, event: str, arg: Any) -> Any:
        nonlocal lines
        if frame.f_code.co_filename != backtest.__file__:
            return None
        lines += event == "line"
        return trace

    sys.settrace(trace)
    try:
        result = run(weights, prices, ZERO, orders=Orders(limit=limit))
    finally:
        sys.settrace(None)
    assert result.weights.iloc[5:7, 0].to_list() == [0.0, 1.0]
    return lines


def test_days_no_order_acts_on_take_the_vectorized_path() -> None:
    # The engine steps through the day the order acts on and the next, whatever the length.
    assert _lines_run(3000) == _lines_run(300)


def _random_case(seed: int) -> tuple[pd.DataFrame, Prices, Costs, float, Orders]:
    """A market with signed zero weights, late listings and delistings, missing opens,
    limits and stops that often fail to fill, and costs and moves that can ruin it."""
    rng = np.random.default_rng(seed)
    n, k = int(rng.integers(3, 120)), int(rng.integers(1, 4))
    dates = pd.bdate_range("2000-01-03", periods=n).as_unit("us")
    vol = float(rng.choice([0.01, 0.05, 0.3]))
    close = 100 * np.exp(np.cumsum(rng.normal(0.0, vol, (n, k)), axis=0))
    open_ = np.roll(close, 1, axis=0) * np.exp(rng.normal(0.0, vol / 2, (n, k)))
    open_[0] = close[0]
    lev = float(rng.choice([1.0, 2.0]))
    w = np.zeros((n, k))
    for t in range(0, n, 10):
        row = rng.choice([0.0, -0.0, 1.0, -1.0, 0.5, -0.5], k)
        w[t : t + 10] = row * min(1.0, lev / max(np.abs(row).sum(), 1e-9))
    for j in range(k):
        if rng.random() < 0.3:  # listed late
            m = int(rng.integers(0, n))
            close[:m, j] = open_[:m, j] = np.nan
            w[:m, j] = rng.choice([0.0, -0.0])
        if rng.random() < 0.3:  # delisted, its last close sometimes 0
            m = int(rng.integers(1, n))
            close[m - 1, j] *= rng.choice([1.0, 0.0])
            close[m:, j] = open_[m:, j] = np.nan
            w[m - 1 :, j] = rng.choice([0.0, -0.0])
    high = np.fmax(open_, close) * 1.01
    low = np.fmin(open_, close) * 0.99

    def frame(x: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(x, index=dates, columns=[f"T{j}" for j in range(k)])

    def prices_at(scale: float) -> pd.DataFrame:
        x = close * (1 + rng.normal(scale, 0.02, (n, k)))
        x[rng.random((n, k)) > 0.4] = np.nan
        return frame(x)

    prices = Prices(open=frame(open_), close=frame(close), high=frame(high), low=frame(low))
    costs = Costs(fee_bps=float(rng.choice([1.0, 5000.0])), borrow_bps=25.0)
    return frame(w), prices, costs, lev, Orders(limit=prices_at(-0.01), stop=prices_at(0.01))


def _bits(weights: pd.DataFrame, prices: Prices, costs: Costs, lev: float, orders: Orders) -> Any:
    try:
        result = run(weights, prices, costs, max_leverage=lev, orders=orders)
    except (ValueError, ZeroDivisionError) as exc:  # a position held over a close of 0
        return f"{type(exc).__name__}: {exc}"
    fields = ("returns", "gross_returns", "turnover", "costs", "borrow", "weights")
    return [getattr(result, f).to_numpy().tobytes() for f in fields], result.start


def _signed_zero_case() -> tuple[pd.DataFrame, Prices, Costs, float, Orders]:
    """A short, then a buy limit that does not fill on the day A closes at 0, after which
    A has no prices: the market day there has a factor below 0."""
    dates = pd.bdate_range("2024-01-02", periods=6).as_unit("us")

    def a(*x: float) -> pd.DataFrame:
        return pd.DataFrame({"A": x}, index=dates)

    prices = Prices(
        open=a(100, 100, 100, 100, NAN, NAN),
        close=a(100, 100, 100, 0.0, NAN, NAN),
        high=a(101, 101, 101, 101, NAN, NAN),
        low=a(99, 99, 99, 50, NAN, NAN),
    )
    weights = a(-1, -1, 1.0000000000000002, 0, 0, 0)
    return weights, prices, ZERO, 1.0, Orders(limit=a(NAN, NAN, 1, NAN, NAN, NAN))


def test_market_days_give_the_bits_of_stepping_through_every_day(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cases = [_signed_zero_case()] + [_random_case(seed) for seed in range(400)]
    fast = [_bits(*case) for case in cases]
    market_days = backtest._market_days

    def every_day_stepped(*args: Any) -> tuple[np.ndarray, ...]:
        *values, other = market_days(*args)
        other[1:] = True
        return (*values, other)

    monkeypatch.setattr(backtest, "_market_days", every_day_stepped)
    for i, (case, bits) in enumerate(zip(cases, fast, strict=True)):
        assert _bits(*case) == bits, f"case {i}"
