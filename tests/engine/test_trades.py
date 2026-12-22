"""The table of trades (D067)."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from backtest_lab.data.prices import read_csv
from backtest_lab.engine.backtest import Costs, Orders, Prices, Result, run
from tests.engine.test_backtest import _monthly
from tests.engine.test_brackets import _bars, _bracket_case, _column, _held_case, level_case
from tests.engine.test_brackets import simulate as simulate_levels
from tests.engine.test_orders import _random_case

HERE = Path(__file__).parent
FEES = Costs(fee_bps=10.0, slippage_bps=0.0, borrow_bps=0.0)
C = FEES.rate
FLAT = (100.0, 100.0, 100.0, 100.0)
NAN = np.nan


def _trades(
    bars: Sequence[tuple[float, ...]], weights: list[float], costs: Costs = FEES, **levels: float
) -> pd.DataFrame:
    """The trades of ticker A on bars of (open, high, low, close), with the same distances
    on every row."""
    given = {name: _column([value] * len(bars)) for name, value in levels.items()}
    orders = Orders(**given) if given else None
    return run(_column(weights), _bars(*bars), costs, orders=orders).trades


@pytest.mark.parametrize("stop_loss", [0.05, 0.01])
def test_trades_equal_those_of_backtesting_py(stop_loss: float) -> None:
    """The 20/50 average, long only, with a stop-loss from the entry's fill and 10 bps a side.

    backtesting_py.csv holds the trades of backtesting.py 0.6.6 on the synthetic bars of
    tests/data/XYZ.csv, all in with commission=0.001 and finalize_trades=True, buying when
    the fast average is above the slow one, once until it is not. It first acts on the bar
    after both averages exist, so the weights here start a day later than they could.
    """
    bars = read_csv(HERE.parent / "data" / "XYZ.csv")
    o, h, lo, close = (
        bars[[f]].set_axis(["XYZ"], axis=1) for f in ("open", "high", "low", "close")
    )
    fast, slow = close.rolling(20).mean(), close.rolling(50).mean()
    weights = (fast > slow).astype(float).where(slow.shift(1).notna())
    result = run(
        weights,
        Prices(open=o, close=close, high=h, low=lo),
        FEES,
        orders=Orders(stop_loss=close * 0 + stop_loss),
    )
    trades = result.trades
    expected = pd.read_csv(HERE / "backtesting_py.csv", parse_dates=["entry", "exit"])
    expected = expected[expected["stop_loss"] == stop_loss].reset_index(drop=True)
    assert len(trades) == len(expected) == 20
    for field in ("entry", "exit"):
        assert (trades[field] == expected[field]).all()
    # The last position is still held: it ends at the last close, as the equity curve does,
    # where backtesting.py sells it at the last bar's open.
    assert trades["reason"].iloc[-1] == "end of data"
    assert trades["exit_price"].iloc[-1] == close["XYZ"].iloc[-1]
    np.testing.assert_allclose(trades["entry_price"], expected["entry_price"], rtol=1e-12)
    ended = slice(None, -1)
    np.testing.assert_allclose(
        trades["exit_price"].iloc[ended], expected["exit_price"].iloc[ended], rtol=1e-12
    )
    # The engine pays the entry's fee on the value before it, backtesting.py on the value
    # after it, which differs by the rate squared.
    np.testing.assert_allclose(
        trades["return"].iloc[ended], expected["return"].iloc[ended], rtol=0, atol=1.1 * C**2
    )
    # Trades opened and closed on one day are rows, though the weights never show them.
    same_day = int((trades["days"] == 0).sum())
    assert same_day == {0.05: 0, 0.01: 7}[stop_loss]
    held = result.weights["XYZ"] != 0
    assert (held & ~held.shift(1, fill_value=False)).sum() == 20 - same_day
    equity = np.prod(1 + result.returns) - 1
    assert trades["profit"].sum() == pytest.approx(equity, rel=0, abs=1e-12)


def test_a_trade_states_its_fills_and_its_return_after_costs() -> None:
    trades = _trades(
        [FLAT, (100, 104, 99, 103), (104, 106, 103, 105), (106, 107, 105, 106)], [1, 1, 0, 0]
    )
    assert len(trades) == 1
    trade = trades.iloc[0]
    assert (trade["ticker"], trade["direction"], trade["reason"]) == ("A", "long", "signal")
    assert (f"{trade['entry']:%Y-%m-%d}", f"{trade['exit']:%Y-%m-%d}") == (
        "2024-01-03",
        "2024-01-05",
    )
    assert (trade["entry_price"], trade["exit_price"], trade["days"]) == (100.0, 106.0, 2)
    # 1 pays its fee and buys 1 - C at 100, which 106 sells for 1.06 (1 - C) less a fee.
    profit = (1 - C) * 1.06 * (1 - C) - 1
    assert trade["profit"] == pytest.approx(profit, rel=1e-12)
    assert trade["return"] == pytest.approx(profit / (1 - C), rel=1e-12)


@pytest.mark.parametrize(
    ("bar", "price", "reason"),
    [
        ((100, 101, 94, 96), 95.0, "stop"),
        ((100, 111, 99, 105), 110.0, "target"),
        ((93, 97, 92, 96), 93.0, "stop"),  # opens through the level
        ((112, 113, 108, 109), 112.0, "target"),
        ((100, 101, 99, 100.5), 100.5, "end of data"),
    ],
)
def test_the_reason_a_long_ended(bar: tuple[float, ...], price: float, reason: str) -> None:
    bars = [FLAT, (100, 101, 99, 100), bar]
    trade = _trades(bars, [1, 1, 1], stop_loss=0.05, take_profit=0.10).iloc[0]
    assert (trade["exit_price"], trade["reason"]) == (pytest.approx(price, rel=1e-12), reason)
    # A position still held is valued at the last close, without the costs of an exit.
    kept = (1 - C) * price / 100 * (1 if reason == "end of data" else 1 - C) - 1
    assert trade["profit"] == pytest.approx(kept, rel=1e-12)


@pytest.mark.parametrize(
    ("bar", "price", "reason"),
    [((100, 106, 99, 104), 105.0, "stop"), ((100, 101, 89, 92), 90.0, "target")],
)
def test_a_trade_opened_and_closed_on_one_day_is_a_row(
    bar: tuple[float, ...], price: float, reason: str
) -> None:
    trades = _trades([FLAT, bar, FLAT], [-1, -1, -1], stop_loss=0.05, take_profit=0.10)
    assert len(trades) == 1  # and no second entry while the target stays short
    trade = trades.iloc[0]
    assert (trade["direction"], trade["days"], trade["reason"]) == ("short", 0, reason)
    assert trade["exit_price"] == pytest.approx(price, rel=1e-12)
    assert trade["return"] == pytest.approx(
        1 - price / 100 - C * price / 100 - C / (1 - C), rel=1e-12
    )


def test_a_flip_ends_one_trade_and_opens_the_next_at_the_same_fill() -> None:
    trades = _trades([FLAT, (100, 101, 99, 100), (110, 111, 98, 99)], [1, -1, -1])
    assert trades["direction"].tolist() == ["long", "short"]
    assert trades["exit"].iloc[0] == trades["entry"].iloc[1]
    assert trades["exit_price"].iloc[0] == trades["entry_price"].iloc[1] == 110.0
    long, value = (1 - C) * 1.1 * (1 - C) - 1, (1 - C) * 1.1
    assert trades["profit"].iloc[0] == pytest.approx(long, rel=1e-12)
    # The turn pays 2 C of the open's value, half of it for the short.
    short = value * (1 - 2 * C) * (1 - 99 / 110) - value * C
    assert trades["profit"].iloc[1] == pytest.approx(short, rel=1e-12)


def test_a_change_of_size_is_part_of_its_trade() -> None:
    free = Costs(fee_bps=0.0, slippage_bps=0.0, borrow_bps=0.0)
    bars = [FLAT, (100, 100, 100, 100), (110, 110, 110, 110), (121, 121, 121, 121), FLAT]
    trades = _trades(bars, [0.5, 1.0, 0.25, 0.0, 0.0], free)
    assert len(trades) == 1
    trade = trades.iloc[0]
    # 0.5 bought at 100, worth 0.55 of 1.05 at 110, where 0.5 is added; three quarters are
    # sold at 121 and the rest at 100.
    assert (trade["entry_price"], trade["exit_price"], trade["days"]) == (100.0, 100.0, 3)
    value = 1.05 * 1.1
    profit = value * (1 + 0.25 * (100 / 121 - 1)) - 1
    assert trade["profit"] == pytest.approx(profit, rel=1e-12)
    assert trade["return"] == pytest.approx(profit / (0.5 + 0.5), rel=1e-12)


def test_a_run_that_never_trades_has_an_empty_table() -> None:
    trades = _trades([FLAT, FLAT, FLAT], [0, 0, 0])
    assert trades.empty
    names = "ticker direction entry entry_price exit exit_price days return profit reason"
    assert trades.columns.tolist() == names.split()


@pytest.mark.parametrize("orders", [False, True])
@pytest.mark.parametrize("bar", [(250, 250, 250, 250), (100, 250, 100, 250)])
def test_a_ruin_ends_the_trades_of_its_day(bar: tuple[float, ...], orders: bool) -> None:
    bars = [FLAT, FLAT, bar, FLAT, FLAT]
    weights: list[float] = [-1, -1, -1, 0, -1]
    trades = _trades(bars, weights, take_profit=0.9) if orders else _trades(bars, weights)
    assert trades[["exit_price", "days", "reason"]].to_numpy().tolist() == [[250.0, 1, "ruin"]]


@pytest.mark.parametrize("held", [-1.0, NAN])
def test_a_ruin_at_the_open_charges_no_exit(held: float) -> None:
    bars = [FLAT, FLAT, (250, 250, 250, 250), FLAT]
    result = run(_column([-1, held, held, held]), _bars(*bars), FEES)
    assert result.costs.tolist() == [pytest.approx(C), 0.0, 0.0]
    # Sold for 1 - C at 100 and worth 2.5 times that at the open that ends the run
    assert result.trades["profit"].tolist() == [pytest.approx(-C - 1.5 * (1 - C), rel=1e-12)]


def test_the_table_is_sorted_by_entry() -> None:
    dates = _column([0.0] * 6).index
    flat = pd.DataFrame(100.0, index=dates, columns=["A", "B"])
    a, b = [0, 0, 0.5, 0, 0.5, 0], [0.5, 0, 0, 0.5, 0, 0]
    weights = pd.DataFrame({"A": a, "B": b}, index=dates, dtype=np.float64)
    trades = run(weights, Prices(flat, flat), FEES).trades
    assert trades["ticker"].tolist() == ["B", "A", "B", "A"]
    assert trades["entry"].is_monotonic_increasing


def test_a_ruin_by_costs_at_the_open_opens_no_trade() -> None:
    # The turn from long to short pays 2 x 60% of the value, so the short is never held.
    dear = Costs(fee_bps=6000.0, slippage_bps=0.0, borrow_bps=0.0)
    trades = _trades([FLAT, FLAT, FLAT, FLAT], [1, -1, -1, -1], dear)
    assert trades[["direction", "days", "reason"]].to_numpy().tolist() == [["long", 1, "ruin"]]


def test_a_trade_the_target_closed_on_the_day_of_a_ruin_keeps_its_reason() -> None:
    a = pd.DataFrame([FLAT, FLAT, FLAT, FLAT])
    b = pd.DataFrame([FLAT, FLAT, (100, 250, 100, 250), FLAT])
    o, h, lo, c = (
        pd.DataFrame({"A": a[i], "B": b[i]}).set_index(_column([NAN] * 4).index) for i in range(4)
    )
    weights = pd.DataFrame({"A": [0.1, 0.0, 0.0, 0.0], "B": [-0.9] * 4}, index=o.index)
    trades = run(weights, Prices(open=o, close=c, high=h, low=lo), FEES).trades
    assert trades[["ticker", "reason"]].to_numpy().tolist() == [["A", "signal"], ["B", "ruin"]]


@pytest.mark.parametrize("seed", range(6))
def test_trades_match_the_ledger_of_a_share_simulation(seed: int) -> None:
    weights, prices, orders = level_case(seed)
    costs = Costs(borrow_bps=300.0)
    result = run(weights, prices, costs, orders=orders, max_leverage=2.0)
    ledger: list[list[Any]] = []
    simulate_levels(weights, prices, orders, costs.rate, 300.0, ledger)
    dates = prices.close.index
    expected = pd.DataFrame(
        [
            (j, "long" if side > 0 else "short", dates[a], p, dates[b], q, b - a, profit, why)
            for j, side, a, p, b, q, why, profit in ledger
        ],
        columns=[
            "ticker",
            "direction",
            "entry",
            "entry_price",
            "exit",
            "exit_price",
            "days",
            "profit",
            "reason",
        ],
    ).sort_values(["entry", "ticker", "exit"], ignore_index=True)
    trades = result.trades.sort_values(["entry", "ticker", "exit"], ignore_index=True)
    assert {"signal", "stop", "target"} <= set(trades["reason"])
    assert (trades["days"] == 0).any()
    pd.testing.assert_frame_equal(
        trades.drop(columns="return"), expected, rtol=1e-9, atol=1e-13, check_dtype=False
    )


def _unexplained(result: Result, prices: Prices) -> float:
    """The change of the equity curve less the trades' profits and the interest on cash,
    relative to the largest value on the way."""
    value = np.append(1.0, np.cumprod(1 + result.returns.to_numpy()))
    outside = 1 - result.at_close.abs().sum(axis=1).to_numpy()[:-1]
    rate = np.broadcast_to(np.asarray(prices.cash_rate, dtype=np.float64), len(prices.close))
    interest = rate[0] + (value[1:-1] * outside * rate[1:-1]).sum()
    explained = result.trades["profit"].sum() + interest
    return float(abs(value[-1] - 1 - explained) / value.max())


def test_the_profits_and_the_interest_add_up_to_the_equity_curve() -> None:
    runs = 0
    for seed in range(100):
        for case in (_random_case, _bracket_case, _held_case):
            weights, prices, costs, leverage, orders = case(seed)
            try:
                result = run(weights, prices, costs, max_leverage=leverage, orders=orders)
            except (ValueError, ZeroDivisionError):  # a position without prices
                continue
            if not (result.returns == -1).any():
                assert _unexplained(result, prices) < 1e-12, f"{case.__name__}({seed})"
                runs += 1
    assert runs > 150
    for seed in range(5):
        weights, prices, costs = _monthly(seed)
        for given in (None, Orders(stop_loss=prices.close * 0 + 0.03)):
            assert _unexplained(run(weights, prices, costs, orders=given), prices) < 1e-12
