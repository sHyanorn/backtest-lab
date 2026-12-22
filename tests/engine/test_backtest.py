from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from backtest_lab.engine.backtest import Costs, Orders, Prices, run

ZERO = Costs(fee_bps=0.0, slippage_bps=0.0)
DATES = pd.bdate_range("2024-01-02", periods=4).as_unit("us")


def _prices(open_: list[list[float]], close: list[list[float]]) -> Prices:
    cols = ["A", "B"]
    return Prices(
        open=pd.DataFrame(open_, index=DATES, columns=cols),
        close=pd.DataFrame(close, index=DATES, columns=cols),
    )


PRICES = _prices(
    open_=[[100, 50], [102, 49], [103, 52], [101, 52]],
    close=[[100, 50], [104, 51], [101, 52], [99, 53]],
)
WEIGHTS = pd.DataFrame(
    [[0.5, 0.5], [0.5, 0.5], [1.0, 0.0], [0.0, 0.0]], index=DATES, columns=["A", "B"]
)


def simulate(
    weights: pd.DataFrame,
    prices: Prices,
    cost_rate: float = 0.0,
    borrow_bps: float | np.ndarray = 0.0,
) -> np.ndarray:
    """Reference: track shares and cash, trade at each open to the previous close's target,
    or not at all when that target is empty in every column after a full one.

    The capital that no position held at the previous close earns that close's cash rate
    overnight, and the shorts held at that close pay `borrow_bps` a year on their value,
    one rate or one for each ticker, 1/252 of it a night.
    """
    o, c = prices.open.to_numpy(), prices.close.to_numpy()
    full = weights.notna().all(axis=1).cummax()
    keeps = (weights.isna().all(axis=1) & full).to_numpy()
    w = weights.fillna(0.0).to_numpy()
    rate = np.broadcast_to(np.asarray(prices.cash_rate, dtype=np.float64), len(o))
    shares = np.zeros(o.shape[1])
    cash, value = 1.0, 1.0
    out = []
    for t in range(1, len(o)):
        held = shares * np.nan_to_num(c[t - 1])
        idle = value - np.abs(held).sum()
        fee = (borrow_bps * np.maximum(-held, 0.0)).sum() / 1e4 / 252
        at_open = cash + shares @ np.nan_to_num(o[t]) + rate[t - 1] * idle - fee
        if keeps[t - 1]:
            cash += rate[t - 1] * idle - fee
            new_value = cash + shares @ np.nan_to_num(c[t])
            out.append(new_value / value - 1)
            value = new_value
            continue
        target = w[t - 1] * at_open
        traded = np.abs(target - shares * np.nan_to_num(o[t])).sum()
        at_open -= cost_rate * traded
        with np.errstate(divide="ignore", invalid="ignore"):
            shares = np.where(w[t - 1] != 0, w[t - 1] * at_open / o[t], 0.0)
        cash = at_open - shares @ np.nan_to_num(o[t])
        new_value = cash + shares @ np.nan_to_num(c[t])
        out.append(new_value / value - 1)
        value = new_value
    return np.array(out)


def test_hand_example_compounds_overnight_and_intraday() -> None:
    result = run(WEIGHTS, PRICES, ZERO)
    day1 = 0.5 * (104 / 102) + 0.5 * (51 / 49) - 1
    # Day 2: shares bought at day 1's open are valued at day 2's open, then rebalanced 50/50.
    v1 = 0.5 / 102 * 104 + 0.5 / 49 * 51
    v2_open = 0.5 / 102 * 103 + 0.5 / 49 * 52
    v2 = v2_open * (0.5 * 101 / 103 + 0.5 * 52 / 52)
    # Day 3: the 50/50 shares from day 2 are valued at the open, then all go into A.
    held_a = v2_open * 0.5 / 103
    held_b = v2_open * 0.5 / 52
    v3_open = held_a * 101 + held_b * 52
    v3 = v3_open * 99 / 101
    expected = [day1, v2 / v1 - 1, v3 / v2 - 1]
    assert result.returns.to_numpy() == pytest.approx(expected, rel=1e-12)
    assert result.returns.to_numpy() == pytest.approx(simulate(WEIGHTS, PRICES), rel=1e-12)


def test_signal_fills_at_next_open_not_same_close() -> None:
    weights = pd.DataFrame(0.0, index=DATES, columns=["A", "B"])
    weights.loc[DATES[1], "A"] = 1.0
    result = run(weights, PRICES, ZERO)
    assert result.returns.loc[DATES[1]] == 0.0
    assert result.returns.loc[DATES[2]] == pytest.approx(101 / 103 - 1)
    assert result.returns.loc[DATES[3]] == pytest.approx(0.0)


def test_cash_earns_zero() -> None:
    flat = pd.DataFrame(0.0, index=DATES, columns=["A", "B"])
    assert (run(flat, PRICES, ZERO).returns == 0.0).all()
    half = flat.assign(A=0.5)
    assert run(half, PRICES, ZERO).returns.loc[DATES[1]] == pytest.approx(0.5 * (104 / 102 - 1))


def test_flat_capital_compounds_at_the_cash_rate() -> None:
    n, rate = 250, 0.0002
    dates = pd.bdate_range("2024-01-02", periods=n + 1).as_unit("us")
    constant = pd.DataFrame(100.0, index=dates, columns=["A"])
    prices = Prices(open=constant, close=constant, cash_rate=rate)
    flat = pd.DataFrame(0.0, index=dates, columns=["A"])
    returns = run(flat, prices).returns
    assert len(returns) == n
    assert np.prod(1 + returns) - 1 == pytest.approx((1 + rate) ** n - 1, rel=1e-10)
    # A short holds its capital, so after the day it is entered neither that capital nor
    # the short's proceeds earn the rate, and it pays its borrow fee.
    short = run(flat.assign(A=-1.0), prices, ZERO).returns
    assert short.iloc[0] == pytest.approx(rate)
    assert short.iloc[1:].to_numpy() == pytest.approx(-25 / 1e4 / 252, rel=1e-9)


def test_flat_capital_earns_the_rate_of_each_night() -> None:
    n = 250
    dates = pd.bdate_range("2024-01-02", periods=n + 1).as_unit("us")
    rates = pd.Series(np.random.default_rng(0).uniform(0, 7e-4, n + 1), index=dates, name="R")
    constant = pd.DataFrame(100.0, index=dates, columns=["A"])
    prices = Prices(open=constant, close=constant, cash_rate=rates)
    returns = run(pd.DataFrame(0.0, index=dates, columns=["A"]), prices).returns
    # The return of day t is the rate of the night after close t-1, set at that close.
    np.testing.assert_allclose(returns.to_numpy(), rates.to_numpy()[:-1], rtol=0, atol=1e-15)
    assert np.prod(1 + returns) - 1 == pytest.approx(np.prod(1 + rates.iloc[:-1]) - 1, rel=1e-12)


def test_a_constant_rate_series_gives_the_returns_of_the_rate() -> None:
    weights, prices = 0.6 * WEIGHTS, replace(PRICES, cash_rate=0.0003)
    series = replace(prices, cash_rate=pd.Series(0.0003, index=DATES, name="R"))
    for field in ("returns", "gross_returns", "turnover", "costs"):
        pd.testing.assert_series_equal(
            getattr(run(weights, series), field),
            getattr(run(weights, prices), field),
            check_exact=True,
        )


def test_matches_share_simulation_with_shorts_and_listing() -> None:
    rng = np.random.default_rng(0)
    n, k = 300, 4
    dates = pd.bdate_range("2020-01-01", periods=n).as_unit("us")
    close = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (n, k)), axis=0)), index=dates)
    open_ = close.shift(1) * np.exp(rng.normal(0, 0.005, (n, k)))
    open_.iloc[0] = close.iloc[0]
    close.iloc[:50, 3] = np.nan  # ticker 3 lists on day 50
    open_.iloc[:50, 3] = np.nan
    raw = rng.normal(0, 1, (n, k))
    raw[:50, 3] = 0.0
    weights = pd.DataFrame(raw / np.abs(raw).sum(axis=1, keepdims=True), index=dates)
    prices = Prices(open=open_, close=close)
    free = Costs(fee_bps=0.0, slippage_bps=0.0, borrow_bps=0.0)
    assert run(weights, prices, free).returns.to_numpy() == pytest.approx(
        simulate(weights, prices), rel=1e-9, abs=1e-12
    )
    # Trading costs and the default borrow fee, then a borrow rate of 30% a year.
    c, b = Costs().rate, 25.0
    assert run(weights, prices).returns.to_numpy() == pytest.approx(
        simulate(weights, prices, c, b), rel=1e-9, abs=1e-12
    )
    dear = Costs(borrow_bps=3000.0)
    assert run(weights, prices, dear).returns.to_numpy() == pytest.approx(
        simulate(weights, prices, c, 3000.0), rel=1e-9, abs=1e-12
    )
    # Positions of gross exposure 0.6, so cash beside longs and shorts earns a rate.
    earning = replace(prices, cash_rate=0.0003)
    assert run(0.6 * weights, earning).returns.to_numpy() == pytest.approx(
        simulate(0.6 * weights, earning, c, b), rel=1e-9, abs=1e-12
    )
    rates = pd.Series(rng.uniform(0, 7e-4, n), index=dates, name="R")
    varying = replace(prices, cash_rate=rates)
    assert run(0.6 * weights, varying).returns.to_numpy() == pytest.approx(
        simulate(0.6 * weights, varying, c, b), rel=1e-9, abs=1e-12
    )


def _monthly(seed: int = 0, n: int = 1500, k: int = 6) -> tuple[pd.DataFrame, Prices, Costs]:
    """Long and short targets of gross exposure 0.9 on the last close of each month and
    empty rows between, one ticker listing on day 200, with interest on cash and a borrow
    rate for each ticker."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2015-01-05", periods=n).as_unit("us")
    names = [f"T{j}" for j in range(k)]
    moves = np.cumsum(rng.normal(0, 0.015, (n, k)), axis=0)
    close = pd.DataFrame(100 * np.exp(moves), index=dates, columns=names)
    open_ = (close.shift(1) * np.exp(rng.normal(0, 0.005, (n, k)))).fillna(close)
    high = open_.where(open_ > close, close) * 1.003
    low = open_.where(open_ < close, close) * 0.997
    raw = rng.normal(0, 1, (n, k))
    raw[:200, -1] = 0.0
    for frame in (open_, close, high, low):
        frame.iloc[:200, -1] = np.nan
    targets = pd.DataFrame(
        0.9 * raw / np.abs(raw).sum(axis=1, keepdims=True), index=dates, columns=names
    )
    month_end = pd.Series(dates.month != np.roll(dates.month, -1), index=dates)
    rates = pd.Series(rng.uniform(0, 7e-4, n), index=dates, name="R")
    prices = Prices(open=open_, close=close, cash_rate=rates, high=high, low=low)
    borrow = dict(zip(names, rng.uniform(25, 3000, k).tolist(), strict=True))
    return targets.where(month_end, axis=0), prices, Costs(borrow_bps=borrow)


@pytest.mark.parametrize("path", ["without orders", "with orders", "a market of returns"])
def test_an_empty_row_after_the_first_full_one_holds_the_shares(path: str) -> None:
    weights, prices, costs = _monthly()
    if path == "a market of returns":
        r = prices.close.pct_change(fill_method=None).fillna(0.0)
        prices = replace(Prices.from_returns(r), cash_rate=prices.cash_rate)
    result = run(weights, prices, costs, orders=Orders() if path == "with orders" else None)
    assert isinstance(costs.borrow_bps, dict)
    rates = np.array(list(costs.borrow_bps.values()))
    expected = simulate(weights, prices, costs.rate, rates)
    np.testing.assert_allclose(result.returns.to_numpy(), expected, rtol=0, atol=1e-12)
    wealth = np.cumprod(1 + expected)
    np.testing.assert_allclose(np.cumprod(1 + result.returns), wealth, rtol=1e-12)
    # The shares trade on the day after each month end alone.
    traded = weights.notna().all(axis=1).shift(1, fill_value=False).iloc[1:]
    assert (result.turnover[~traded] == 0.0).all() and (result.turnover[traded] > 0.1).all()
    # The rows before the first full one are flat.
    first = traded.idxmax()
    assert result.start == first
    assert (result.weights.loc[:first].iloc[:-1] == 0.0).all().all()


def test_an_empty_row_beside_a_value_is_flat() -> None:
    nan = np.nan
    weights = pd.DataFrame(
        {"A": [0.5, nan, 0.5, nan, nan], "B": [0.5, nan, nan, nan, 0.5]},
        index=pd.bdate_range("2024-01-02", periods=5).as_unit("us"),
    )
    constant = weights * 0.0 + 100.0
    constant = constant.fillna(100.0)
    held = run(weights, Prices(open=constant, close=constant), ZERO).weights
    # Held over the empty second row, flat from the third, and so held flat over the fourth.
    assert held.to_numpy().tolist() == [[0.5, 0.5], [0.5, 0.5], [0.0, 0.0], [0.0, 0.0]]


@pytest.mark.parametrize("orders", [None, Orders()])
@pytest.mark.parametrize("price", [250.0, 200.0])  # a loss beyond the capital, and all of it
@pytest.mark.filterwarnings("error")
def test_a_ruin_at_the_open_of_a_held_day_leaves_no_weights(
    price: float, orders: Orders | None
) -> None:
    dates = pd.bdate_range("2024-01-02", periods=5).as_unit("us")
    bars = pd.DataFrame({"A": [100.0, 100.0, price, price, price]}, index=dates)
    short = pd.DataFrame({"A": [-1.0] + [np.nan] * 4}, index=dates)
    result = run(short, Prices(bars, bars, high=bars, low=bars), ZERO, orders=orders)
    assert result.weights["A"].tolist() == [-1.0, 0.0, 0.0, 0.0]
    assert result.returns.tolist() == [0.0, -1.0, 0.0, 0.0]


@pytest.mark.parametrize("prices", [(107.77, 107.13, 215.54), (131.59, 140.90, 263.18)])
def test_a_held_short_at_twice_its_price_leaves_no_weights_whatever_the_rounding(
    prices: tuple[float, float, float],
) -> None:
    # The value is 0 at the third price: the first rounds the day's factor to 0 and the
    # value of the shares and the cash to 1e-16, the second the other way round.
    entry, later, twice = prices
    dates = pd.bdate_range("2024-01-02", periods=5).as_unit("us")
    bars = pd.DataFrame({"A": [entry, entry, later, twice, twice]}, index=dates)
    short = pd.DataFrame({"A": [-1.0] + [np.nan] * 4}, index=dates)
    result = run(short, Prices(bars, bars), replace(ZERO, borrow_bps=0.0))
    assert result.weights["A"].iloc[2:].tolist() == [0.0, 0.0]
    assert result.returns.iloc[2:].tolist() == [pytest.approx(-1.0, rel=1e-15), 0.0]


def test_a_held_position_without_prices_is_refused() -> None:
    weights = pd.DataFrame(np.nan, index=DATES, columns=["A", "B"])
    weights.iloc[0] = 0.5
    close = PRICES.close.copy()
    close.iloc[2, 1] = np.nan
    with pytest.raises(ValueError, match="position in B on 2024-01-05 without overnight prices"):
        run(weights, replace(PRICES, close=close), ZERO)


def _constant(dates: pd.DatetimeIndex, tickers: list[str]) -> Prices:
    constant = pd.DataFrame(100.0, index=dates, columns=tickers)
    return Prices(open=constant, close=constant)


def test_a_short_pays_the_yearly_borrow_fee_a_night_at_a_time() -> None:
    # A -1 short held at 252 closes pays 25 bps a year, 1/252 of it a night, on the
    # capital the fees of the nights before left: $2,496.89 on $1,000,000.
    dates = pd.bdate_range("2024-01-02", periods=254).as_unit("us")
    short = pd.DataFrame(-1.0, index=dates, columns=["A"])
    returns = run(short, _constant(dates, ["A"]), ZERO).returns
    assert 1_000_000 * (1 - np.prod(1 + returns)) == pytest.approx(2496.89, abs=0.005)


def test_a_short_pays_for_each_close_it_is_held_at() -> None:
    # Traded at the opens of days 1 and 4, so held at closes 1 to 3: the entry day pays
    # nothing, the nights after closes 1 to 3 are paid on days 2 to 4, and day 5 nothing.
    dates = pd.bdate_range("2024-01-02", periods=6).as_unit("us")
    short = pd.DataFrame({"A": [-1.0, -1.0, -1.0, 0.0, 0.0, 0.0]}, index=dates)
    returns = run(short, _constant(dates, ["A"]), ZERO).returns
    night = 25 / 1e4 / 252
    assert list(returns) == [0.0, *[pytest.approx(-night, rel=1e-9)] * 3, 0.0]


def test_each_ticker_pays_its_own_borrow_rate() -> None:
    dates = pd.bdate_range("2024-01-02", periods=6).as_unit("us")
    weights = pd.DataFrame(
        {"A": [-0.25] * 3 + [0.0] * 3, "B": [-0.75] * 3 + [0.0] * 3}, index=dates
    )
    costs = Costs(fee_bps=0.0, slippage_bps=0.0, borrow_bps={"A": 25.0, "B": 3000.0})
    result = run(weights, _constant(dates, ["A", "B"]), costs)
    night = (0.25 * 25 + 0.75 * 3000) / 1e4 / 252
    assert list(result.borrow) == [0.0, *[pytest.approx(night, rel=1e-12)] * 3, 0.0]
    assert list(result.returns) == [0.0, *[pytest.approx(-night, rel=1e-9)] * 3, 0.0]


def test_a_short_in_a_ticker_without_a_borrow_rate_is_refused() -> None:
    weights = pd.DataFrame({"A": [1.0, 1.0, 0.0, 0.0], "B": [0.0, 0.0, -1.0, 0.0]}, index=DATES)
    with pytest.raises(ValueError, match="no borrow rate for B"):
        run(weights, PRICES, Costs(borrow_bps={"A": 25.0}))
    # A ticker held only long needs none.
    run(weights.clip(lower=0.0), PRICES, Costs(borrow_bps={}))


def test_a_long_only_run_is_unchanged_by_the_borrow_rate() -> None:
    rng = np.random.default_rng(1)
    n, k = 300, 3
    dates = pd.bdate_range("2020-01-01", periods=n).as_unit("us")
    close = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (n, k)), axis=0)), index=dates)
    open_ = close.shift(1) * np.exp(rng.normal(0, 0.005, (n, k)))
    open_.iloc[0] = close.iloc[0]
    rates = pd.Series(rng.uniform(0, 7e-4, n), index=dates, name="R")
    prices = Prices(open=open_, close=close, cash_rate=rates)
    raw = rng.uniform(0, 1, (n, k))
    weights = pd.DataFrame(0.8 * raw / raw.sum(axis=1, keepdims=True), index=dates)
    free = run(weights, prices, Costs(borrow_bps=0.0))
    for costs in (Costs(borrow_bps=25.0), Costs(borrow_bps=3000.0), Costs(borrow_bps={})):
        result = run(weights, prices, costs)
        for field in ("returns", "gross_returns", "turnover", "costs", "borrow"):
            pd.testing.assert_series_equal(
                getattr(result, field), getattr(free, field), check_exact=True
            )


def test_warmup_rows_are_flat_and_start_is_reported() -> None:
    weights = WEIGHTS.copy()
    weights.iloc[:2] = np.nan
    result = run(weights, PRICES, ZERO)
    assert result.start == DATES[3]
    assert (result.returns.loc[: DATES[2]] == 0.0).all()


def test_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="gross exposure"):
        run(WEIGHTS * 2, PRICES, ZERO)
    with pytest.raises(ValueError, match="no prices"):
        run(WEIGHTS.rename(columns={"B": "C"}), PRICES, ZERO)
    open_ = PRICES.open.copy()
    open_.loc[DATES[2], "A"] = np.nan
    gap = Prices(open=open_, close=PRICES.close)
    with pytest.raises(ValueError, match="without overnight prices"):
        run(WEIGHTS, gap, ZERO)
    with pytest.raises(ValueError, match="one rate per price date"):
        replace(PRICES, cash_rate=pd.Series(0.0, index=DATES[1:], name="R"))
    with pytest.raises(ValueError, match="needs a name"):
        replace(PRICES, cash_rate=pd.Series(0.0, index=DATES))
    # A yearly or percent figure, or a gap, given as a daily rate
    for rate in (0.05, 5.0, np.nan, pd.Series([0.0, np.nan, 0.0, 0.0], index=DATES, name="R")):
        with pytest.raises(ValueError, match="daily rate"):
            replace(PRICES, cash_rate=rate)


def test_ruin_stops_the_backtest() -> None:
    prices = _prices(
        open_=[[100, 50], [100, 50], [250, 50], [250, 50]],
        close=[[100, 50], [100, 50], [250, 50], [300, 50]],
    )
    short = pd.DataFrame([[-1.0, 0.0]] * 4, index=DATES, columns=["A", "B"])
    returns = run(short, prices, ZERO).returns.to_numpy()
    assert list(returns) == [0.0, -1.0, 0.0]


def test_costs_match_share_simulation() -> None:
    costs = Costs(fee_bps=1.0, slippage_bps=5.0)
    result = run(WEIGHTS, PRICES, costs)
    assert result.returns.to_numpy() == pytest.approx(
        simulate(WEIGHTS, PRICES, costs.rate), rel=1e-12
    )
    # Day 1 builds the position from cash: turnover is the gross exposure.
    assert result.turnover.iloc[0] == pytest.approx(1.0)
    assert result.costs.iloc[0] == pytest.approx(6e-4)
    assert (1 + result.returns.iloc[0]) == pytest.approx(
        (1 - 6e-4) * (1 + result.gross_returns.iloc[0])
    )


def test_single_asset_has_no_drift_trading() -> None:
    weights = pd.DataFrame({"A": [1.0, 1.0, 1.0, 1.0], "B": 0.0}, index=DATES)
    result = run(weights, PRICES)
    assert list(result.turnover) == pytest.approx([1.0, 0.0, 0.0])


def test_default_costs_are_on() -> None:
    assert Costs().rate > 0
    assert (run(WEIGHTS, PRICES).returns < run(WEIGHTS, PRICES, ZERO).returns).all()


def test_weights_may_cover_a_subset_of_tickers() -> None:
    weights = pd.DataFrame({"A": [np.nan, 1.0, 1.0, 1.0]}, index=DATES)
    result = run(weights, PRICES, ZERO)
    assert result.start == DATES[2]
    assert list(result.weights.columns) == ["A", "B"]


def test_row_with_any_nan_is_flat() -> None:
    weights = pd.DataFrame(
        {"A": [0.5, 0.5, 0.5, 0.5], "B": [np.nan, np.nan, 0.5, 0.5]}, index=DATES
    )
    result = run(weights, PRICES, ZERO)
    assert result.start == DATES[3]
    assert (result.returns.loc[: DATES[2]] == 0.0).all()
    assert (result.weights.loc[: DATES[2]] == 0.0).all().all()


def test_weights_must_cover_every_price_date() -> None:
    with pytest.raises(ValueError, match="one row per price date"):
        run(WEIGHTS.iloc[::2], PRICES)


@pytest.mark.parametrize(
    "kwargs",
    [{"fee_bps": -1.0}, {"slippage_bps": -1.0}, {"borrow_bps": -1.0}, {"borrow_bps": {"A": -1.0}}],
)
def test_negative_costs_are_rejected(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="non-negative"):
        Costs(**kwargs)


@pytest.mark.parametrize(
    ("open_a", "close_a", "weight", "leverage"),
    [
        (250.0, 625.0, -1.0, 1.0),  # short: overnight and intraday factors both negative
        (100.0, 40.0, 2.0, 2.0),  # 2x long: -60% intraday
        (200.0, 200.0, -1.0, 1.0),  # short wiped out exactly at the open, with costs
    ],
)
def test_ruin_is_detected_in_any_leg(
    open_a: float, close_a: float, weight: float, leverage: float
) -> None:
    prices = _prices(
        open_=[[100, 50], [100, 50], [open_a, 50], [open_a, 50]],
        close=[[100, 50], [100, 50], [close_a, 50], [close_a, 50]],
    )
    weights = pd.DataFrame([[weight, 0.0]] * 4, index=DATES, columns=["A", "B"])
    result = run(weights, prices, max_leverage=leverage)
    assert list(result.returns) == [pytest.approx(-6e-4 * abs(weight)), -1.0, 0.0]
    assert np.isfinite(result.turnover).all()
    assert result.turnover.iloc[-1] == 0.0
    assert (result.weights.iloc[-1] == 0.0).all()


RETURNS = pd.DataFrame(
    {"M": [0.01, 0.02, -0.03, 0.04, 0.05]},
    index=pd.bdate_range("2024-01-02", periods=5).as_unit("us"),
)


def test_returns_only_market_fills_at_the_next_close() -> None:
    # Decided at close 1, traded at close 2, so it earns days 3 and 4. A fill at the
    # signal's own close (an open equal to the previous close) would earn days 2 and 3.
    prices = Prices.from_returns(RETURNS)
    weights = pd.DataFrame({"M": [0.0, 1.0, 1.0, 0.0, 0.0]}, index=RETURNS.index)
    r = RETURNS["M"].to_numpy()
    assert list(run(weights, prices, ZERO).returns) == pytest.approx([0, 0, r[3], r[4]], abs=1e-15)
    # Costs are paid at the closes where the position is entered and left.
    c = Costs().rate
    assert list(run(weights, prices).returns) == pytest.approx(
        [0, -c, r[3], (1 + r[4]) * (1 - c) - 1], abs=1e-15
    )


@pytest.mark.parametrize("bad", [np.nan, np.inf, -1.0])
def test_returns_only_market_rejects_invalid_returns(bad: float) -> None:
    returns = RETURNS.copy()
    returns.iloc[2, 0] = bad
    with pytest.raises(ValueError, match="finite and above -1"):
        Prices.from_returns(returns)
