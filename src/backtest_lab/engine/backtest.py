"""Vectorized daily backtest with next-open fills (see D013), and limit and stop orders
filled inside the next bar (D057)."""

import bisect
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from typing import cast

import numpy as np
import pandas as pd

from backtest_lab.engine.metrics import ANNUALIZATION
from backtest_lab.engine.trades import STOP, TARGET, Fills, trade_table

LEVERAGE_TOL = 1e-9
# A daily cash rate larger than this in size is a yearly or percent figure; the highest
# 3-month Treasury yield, 17% a year in 1981, is about 0.0007 a day.
MAX_CASH_RATE = 0.001
# Trading days between the first and the last close of a daily return's price span:
# the return of row t runs from close t-1 to close t. The target from close t-2, which
# earns its overnight leg, counts as a feature of the row (D036).
INFORMATION_SPAN = 1


@dataclass(frozen=True)
class Costs:
    """Costs in basis points: fees and slippage per unit of traded notional (D014), and
    the yearly fee on the value of a short, one rate for every ticker or a rate for each
    ticker the weights short (D056)."""

    fee_bps: float = 1.0
    slippage_bps: float = 5.0
    borrow_bps: float | Mapping[str, float] = 25.0

    def __post_init__(self) -> None:
        if isinstance(self.borrow_bps, Mapping):
            object.__setattr__(self, "borrow_bps", dict(self.borrow_bps))
            borrow = list(self.borrow_bps.values())
        else:
            borrow = [self.borrow_bps]
        if min(self.fee_bps, self.slippage_bps, *borrow) < 0:
            raise ValueError("costs must be non-negative")

    def __hash__(self) -> int:
        borrow = self.borrow_bps
        key = tuple(sorted(borrow.items())) if isinstance(borrow, Mapping) else borrow
        return hash((self.fee_bps, self.slippage_bps, key))

    @property
    def rate(self) -> float:
        return (self.fee_bps + self.slippage_bps) / 1e4


@dataclass(frozen=True)
class Prices:
    """Total-return adjusted open and close panels: dates x tickers.

    `cash_rate` is the return of capital outside positions on the night after each close
    (D051): one daily rate, or a series of one rate per date, set at that date's close and
    named after its source, which trials and reports record (D052). `high` and `low`,
    adjusted like the open, are needed only by limit and stop orders (D057).
    """

    open: pd.DataFrame
    close: pd.DataFrame
    cash_rate: float | pd.Series = 0.0
    high: pd.DataFrame | None = None
    low: pd.DataFrame | None = None

    def __post_init__(self) -> None:
        panels = [self.open] + [p for p in (self.high, self.low) if p is not None]
        if not all(
            p.index.equals(self.close.index) and p.columns.equals(self.close.columns)
            for p in panels
        ):
            raise ValueError("open, close, high and low must share index and columns")
        if not self.close.index.is_monotonic_increasing or self.close.index.has_duplicates:
            raise ValueError("dates must be strictly increasing")
        if isinstance(self.cash_rate, pd.Series):
            if not self.cash_rate.index.equals(self.close.index):
                raise ValueError("a cash rate series needs one rate per price date")
            if not isinstance(self.cash_rate.name, str):
                raise ValueError("a cash rate series needs a name, which trials record")
        if not (np.abs(np.asarray(self.cash_rate, dtype=np.float64)) <= MAX_CASH_RATE).all():
            raise ValueError(f"a cash rate is a daily rate of at most {MAX_CASH_RATE} in size")

    @property
    def recorded_cash_rate(self) -> float | str:
        """The cash rate as trials and reports record it: the daily rate, or the series'
        name."""
        rate = self.cash_rate
        return str(rate.name) if isinstance(rate, pd.Series) else float(rate)

    @classmethod
    def from_raw(
        cls,
        open_: pd.DataFrame,
        close: pd.DataFrame,
        adj_close: pd.DataFrame,
        *,
        high: pd.DataFrame | None = None,
        low: pd.DataFrame | None = None,
    ) -> "Prices":
        """Apply the close's adjustment factor to the open, high and low of the same day."""
        factor = adj_close / close
        return cls(
            open=open_ * factor,
            close=adj_close,
            high=None if high is None else high * factor,
            low=None if low is None else low * factor,
        )

    @classmethod
    def from_returns(cls, returns: pd.DataFrame) -> "Prices":
        """A market known only by its close-to-close total returns (D044).

        The close is wealth compounded from 1 and each open is the same day's close,
        so a target decided at close t-1 is traded at close t: the next close.
        """
        r = returns.to_numpy(dtype=np.float64)
        if not (np.isfinite(r).all() and (r > -1).all()):
            raise ValueError("returns must be finite and above -1")
        close = pd.DataFrame(
            np.cumprod(1 + r, axis=0), index=returns.index, columns=returns.columns
        )
        return cls(open=close.copy(), close=close)


@dataclass(frozen=True)
class Orders:
    """Prices that make the targets decided at a close fill inside the next bar (D057),
    and distances at which the positions held on the next day exit (D065).

    Each frame has one row per price date and a column for any ticker; NaN, or a ticker
    without a column, trades at the open. The target of a cell is a buy if it is above the
    weight at that close and a sell if below. A buy limit fills where the bar trades at or
    below it, a buy stop where it trades at or above it, and sells the other way round. The
    fill is at the open when the open already meets either price; otherwise at the stop if
    the bar reaches it and then at the limit, so a limit and a stop on one target are a
    bracket in which the stop counts first. An order that does not fill expires at that
    day's close and the position keeps its shares.

    `stop_loss` and `take_profit` are fractions of a position's entry price, the price at
    which the trade that opened it from zero or from the other side filled; resizing keeps
    it. A long exits in full at its entry price times 1 - stop_loss or 1 + take_profit, a
    short at 1 + stop_loss or 1 - take_profit: at the open when the open is through either,
    else at the stop-loss when the bar reaches it and then at the take-profit. A position
    entered at the open is checked from that bar, one entered inside the bar from the next,
    and inside a bar the levels come before the target's own limit or stop. After an exit
    the ticker stays flat until its target is zero or on the other side.

    On a row of weights that holds the shares, a limit or stop is ignored and a distance
    still acts (D066).
    """

    limit: pd.DataFrame | None = None
    stop: pd.DataFrame | None = None
    stop_loss: pd.DataFrame | None = None
    take_profit: pd.DataFrame | None = None


@dataclass(frozen=True)
class Result:
    """Daily series from the second price date on.

    Returns before `start` are those of a flat warm-up: slice from `start` before
    computing metrics.
    """

    returns: pd.Series  # net daily returns
    gross_returns: pd.Series  # before fees and slippage
    turnover: pd.Series  # sum of |weight change| traded at each open
    costs: pd.Series  # fraction of the open's value paid in fees and slippage
    borrow: pd.Series  # fraction of the previous close's value paid to borrow its shorts
    weights: pd.DataFrame  # positions held from each day's open or fill, 0 from the day of an exit
    start: pd.Timestamp | None  # first date whose return follows a valid signal
    fills: Fills = field(repr=False)  # what the run traded each day

    @cached_property
    def trades(self) -> pd.DataFrame:
        """One row per trade, by entry date (D067).

        A trade runs from the fill that opens a position from zero or from the other side
        to the fill that closes or turns it, so one opened and closed on one day is a row
        though `weights` never shows it. A change of size in between is part of the trade.

        `entry` and `exit` are the dates and `entry_price` and `exit_price` the adjusted
        prices, before costs, of those two fills, and `days` the trading days between them.
        `profit` is what the trade adds to a starting capital of 1, after fees, slippage and
        the borrow fee and with every resize; `return` is that profit over the value bought,
        or sold short, to open and to enlarge the position. `reason` is "signal" for a
        target that closed or turned the position, at the open or through its limit or
        stop order, "stop" or "target" for its stop-loss or take-profit distance, "end of
        data" for a position still held at its last close, valued there without an exit's
        costs, and "ruin" for the day the capital is gone.

        The profits add up to the change of the equity curve less the interest on cash,
        within 1e-12 of the curve's highest value, except after a ruin, where the curve
        stops at zero.
        """
        return trade_table(self.fills, self.weights.index, self.weights.columns)

    @property
    def at_close(self) -> pd.DataFrame:
        """The weights at each day's close, after the day's move."""
        out = np.zeros(self.weights.shape)
        out[:, self.fills.columns] = self.fills.at_close()[1:]
        return pd.DataFrame(out, index=self.weights.index, columns=self.weights.columns)


def _borrow_rate(costs: Costs, tickers: pd.Index, short: np.ndarray) -> np.ndarray:
    """The fee a night on the value of a short in each of `tickers`; those marked in
    `short` are shorted, so need a rate."""
    borrow = costs.borrow_bps
    if not isinstance(borrow, Mapping):
        return np.full(len(tickers), borrow / 1e4 / ANNUALIZATION)
    missing = [t for t, s in zip(tickers, short, strict=True) if s and t not in borrow]
    if missing:
        raise ValueError(f"no borrow rate for {missing[0]}, which the weights short")
    return np.array([borrow.get(t, 0.0) / 1e4 / ANNUALIZATION for t in tickers])


def _check_frame(frame: pd.DataFrame, prices: Prices, what: str) -> None:
    unknown = frame.columns.difference(prices.close.columns)
    if len(unknown):
        raise ValueError(f"no prices for {list(unknown)}")
    if not frame.index.equals(prices.close.index):
        raise ValueError(f"{what} must have one row per price date")


def check_frames(weights: pd.DataFrame, orders: Orders | None, prices: Prices) -> None:
    """Raise the ValueError `run` raises for weights or orders that do not have one row per
    price date and a column only for tickers with prices, or for distances not above 0."""
    _check_frame(weights, prices, "weights")
    if orders is None:
        return
    for frame in (orders.limit, orders.stop, orders.stop_loss, orders.take_profit):
        if frame is not None:
            _check_frame(frame, prices, "orders")
    for frame in (orders.stop_loss, orders.take_profit):
        if frame is not None and (frame.to_numpy(dtype=np.float64) <= 0).any():
            raise ValueError("stop-loss and take-profit distances must be above 0")


def run(
    weights: pd.DataFrame,
    prices: Prices,
    costs: Costs = Costs(),  # noqa: B008 (immutable)
    *,
    max_leverage: float = 1.0,
    orders: Orders | None = None,
) -> Result:
    """Backtest target weights decided at each close and filled at the next open.

    The return of day t is (1 + overnight)(1 - cost)(1 + intraday) - 1: the
    positions held from the previous open earn the gap from the previous close
    to today's open, costs are paid on the notional traded to reach the previous
    close's target, and the new positions earn the move to today's close.
    The overnight leg also pays the previous close's cash rate on the capital outside
    positions at that close, 1 minus their gross exposure, so neither a short's capital
    nor its proceeds earn it (D051), and the shorts held at that close pay the borrow
    fee on their value, a 252nd of the yearly rate (D056).

    Rows before the first full one (warm-up) are flat. After it, a row that is NaN in every
    column holds the shares: nothing trades at the next open and the positions drift with
    their prices, which can take gross exposure above `max_leverage` (D066). A row with some
    NaN is flat, and tickers without a column have zero weight.

    With `orders`, a target trades at the price where its order fills inside the next bar,
    or not at all (D057), and a position exits at its stop-loss or take-profit (D065). With
    orders, the days an empty row holds shares are stepped one by one, so 20 tickers
    rebalanced monthly over 8,500 days take about 0.5 s with a stop-loss, where they take
    0.03 s without orders (D066).
    """
    return run_with_takeovers(weights, prices, costs, {}, max_leverage=max_leverage, orders=orders)


def run_with_takeovers(
    weights: pd.DataFrame,
    prices: Prices,
    costs: Costs,
    takeover: Mapping[pd.Timestamp, Result],
    *,
    max_leverage: float = 1.0,
    orders: Orders | None = None,
) -> Result:
    """`run` for walk-forward analysis, which goes on from other runs' positions (D066).

    At the open after each close in `takeover`, the run trades to the weights the result
    given there has at that close, whatever the row, its limit and its stop say, and goes on
    with that result's entry prices and with the tickers a level keeps flat in it. These
    weights may exceed `max_leverage`.
    """
    check_frames(weights, orders, prices)
    empty = weights.isna().to_numpy()
    valid = ~empty.any(axis=1)
    taken = {cast(int, weights.index.get_loc(t)): own for t, own in takeover.items()}
    valid[list(taken)] = True
    holds = empty.all(axis=1) & np.logical_or.accumulate(valid)
    holds[list(taken)] = False
    keeps = np.append(False, holds[:-1])  # days that keep their shares, from the row before
    tickers = prices.close.columns
    w_all = weights.reindex(columns=tickers).fillna(0.0).to_numpy(dtype=np.float64, copy=True)
    w_all[~valid] = 0.0
    for row, own in taken.items():
        w_all[row] = own.at_close.loc[weights.index[row]].to_numpy()
    capped = np.delete(w_all, list(taken), axis=0) if taken else w_all
    if (np.abs(capped).sum(axis=1) > max_leverage + LEVERAGE_TOL).any():
        raise ValueError(f"gross exposure above {max_leverage}")

    # Only tickers that are ever held affect the result.
    active = np.flatnonzero((w_all != 0).any(axis=0))
    w = w_all[:, active]
    borrow_rate = _borrow_rate(costs, tickers[active], (w < 0).any(axis=0))
    o = prices.open.to_numpy(dtype=np.float64)[:, active]
    c = prices.close.to_numpy(dtype=np.float64)[:, active]
    n, k = c.shape
    # night[t]: the rate set at close t-1 for the night before day t's open
    night = np.zeros(n)
    night[1:] = np.broadcast_to(np.asarray(prices.cash_rate, dtype=np.float64), n)[:-1]
    if orders is not None:
        ordered = valid.copy()
        ordered[list(taken)] = False
        at = _fill_prices(orders, prices, ordered, active)
        states = {row + 1: _state(own, row, len(tickers), active) for row, own in taken.items()}
        levels = _levels(orders, prices, valid | holds, active)
        fills, turnover, borrow, held = _run_orders(
            w,
            keeps,
            o,
            c,
            at,
            levels,
            states,
            night,
            borrow_rate,
            costs.rate,
            max_leverage,
            prices,
            active,
        )
        return _result(fills, turnover, borrow, held, valid, prices)
    # held[t]: weights traded at the open of day t (the target from close t-1)
    held = np.zeros((n, k))
    held[1:] = w[:-1]
    if keeps.any():
        held = _drift(held, keeps, o, c, night, borrow_rate)
    prev = np.zeros((n, k))
    prev[1:] = held[:-1]
    with np.errstate(invalid="ignore", divide="ignore"):
        r_on = np.zeros((n, k))
        r_on[1:] = o[1:] / c[:-1] - 1
        r_id = c / o - 1
    _require_prices(r_on, prev != 0, prices, active, "overnight")
    _require_prices(r_id, held != 0, prices, active, "intraday")
    r_on = np.where(prev != 0, r_on, 0.0)
    r_id = np.where(held != 0, r_id, 0.0)

    with np.errstate(invalid="ignore", divide="ignore"):
        f_id = 1 + (held * r_id).sum(axis=1)
        # Weights at the previous close, after drifting with the previous day's intraday move.
        drifted = np.zeros((n, k))
        drifted[1:] = prev[1:] * (1 + r_id[:-1]) / f_id[:-1, None]
        idle = 1 - np.abs(drifted).sum(axis=1)
        borrow = (np.maximum(-drifted, 0.0) * borrow_rate).sum(axis=1)
        f_on = 1 + (drifted * r_on).sum(axis=1) + idle * night - borrow
        held[keeps & (f_on <= 0)] = 0.0  # nothing is held after an open that ends the run
        at_open = drifted * (1 + r_on) / f_on[:, None]
    turnover = np.where((f_on > 0) & ~keeps, np.abs(held - at_open).sum(axis=1), 0.0)
    no_exit = np.zeros((n, k), dtype=np.int8)
    fills = Fills(
        open=o,
        close=c,
        fill=np.where(keeps[:, None], np.nan, o),
        position=held,
        open_exit=no_exit,
        bar_exit=no_exit,
        level=np.zeros((n, k)),
        locked=no_exit,
        overnight=f_on,
        cost=costs.rate * turnover,
        intraday=f_id,
        paid=np.zeros(n),
        borrow_rate=borrow_rate,
        rate=costs.rate,
        columns=active,
    )
    return _result(fills, turnover, borrow, held, valid, prices)


def _drift(
    held: np.ndarray,
    keeps: np.ndarray,
    o: np.ndarray,
    c: np.ndarray,
    night: np.ndarray,
    borrow_rate: np.ndarray,
) -> np.ndarray:
    """The weights at each open: `held` where the day trades to it and, on the days that
    keep their shares, those of the last trade's shares and the cash beside them."""
    n = len(held)
    last = np.maximum.accumulate(np.where(keeps, 0, np.arange(n)))
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        # Per unit of the value after the last trade
        shares = np.where(held != 0, held / o, 0.0)[last]
        at_open, at_close = (np.where(shares != 0, shares * p, 0.0) for p in (o, c))
        cash = 1 - held.sum(axis=1)
        # The capital outside positions at a close is the cash and this, below 0 for shorts.
        beside = at_close.sum(axis=1) - np.abs(at_close).sum(axis=1)
        fee = (np.maximum(-at_close, 0.0) * borrow_rate).sum(axis=1)
        for t in np.flatnonzero(keeps):
            cash[t] = cash[t - 1] + (cash[t - 1] + beside[t - 1]) * night[t] - fee[t - 1]
        value = (cash + at_open.sum(axis=1))[:, None]
        weights = np.where((shares != 0) & ~(value <= 0), at_open / value, 0.0)
    return np.where(keeps[:, None], weights, held)


def _state(
    result: Result, row: int, n_tickers: int, active: np.ndarray
) -> tuple[list[float], list[float]]:
    """The entry prices at the close of `row` and the sides on which a level keeps a ticker
    flat after it, for the tickers in `active`."""
    entry, locked = np.full(n_tickers, np.nan), np.zeros(n_tickers)
    entry[result.fills.columns] = result.fills.entry_prices()[row]
    locked[result.fills.columns] = result.fills.locked[row]
    return entry[active].tolist(), locked[active].tolist()


def _result(
    fills: Fills,
    turnover: np.ndarray,
    borrow: np.ndarray,
    held: np.ndarray,
    valid: np.ndarray,
    prices: Prices,
) -> Result:
    """The daily series from each day's factors and costs in `fills`."""
    tickers = prices.close.columns
    f_on, cost, f_id, paid = fills.overnight, fills.cost, fills.intraday, fills.paid
    n = len(f_on)
    # A day whose wealth reaches zero or below ends the backtest: -1, then flat.
    day = fills.ruin()
    with np.errstate(invalid="ignore"):
        net = f_on * (1 - cost) * (f_id - paid) - 1
        gross = f_on * f_id - 1
    cost = cost + (1 - cost) * paid
    if day < n:
        net[day], gross[day] = -1.0, max(min(gross[day], 0.0), -1.0)
        net[day + 1 :] = gross[day + 1 :] = 0.0
        turnover[day + 1 :] = cost[day + 1 :] = borrow[day + 1 :] = 0.0
        held[day + 1 :] = 0.0

    held_all = np.zeros((n, len(tickers)))
    held_all[:, fills.columns] = held
    index = prices.close.index
    valid_from = np.flatnonzero(valid[:-1])
    start = pd.Timestamp(index[valid_from[0] + 1]) if len(valid_from) else None
    return Result(
        returns=pd.Series(net[1:], index=index[1:], name="returns"),
        gross_returns=pd.Series(gross[1:], index=index[1:], name="gross_returns"),
        turnover=pd.Series(turnover[1:], index=index[1:], name="turnover"),
        costs=pd.Series(cost[1:], index=index[1:], name="costs"),
        borrow=pd.Series(borrow[1:], index=index[1:], name="borrow"),
        weights=pd.DataFrame(held_all[1:], index=index[1:], columns=tickers),
        start=start,
        fills=fills,
    )


def _order_prices(
    frame: pd.DataFrame | None, prices: Prices, valid: np.ndarray, active: np.ndarray
) -> np.ndarray:
    """Row t: the price set at close t-1 for day t, NaN where none is set."""
    n = len(valid)
    out = np.full((n, len(active)), np.nan)
    if frame is None:
        return out
    p = frame.reindex(columns=prices.close.columns).to_numpy(dtype=np.float64)[:, active]
    out[1:] = np.where(valid[:-1, None], p[:-1], np.nan)
    return out


def _fill_prices(
    orders: Orders, prices: Prices, valid: np.ndarray, active: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where a buy and a sell decided at close t-1 fill on day t, NaN where they do not,
    and the days whose order cannot be judged for want of a high or a low."""
    if prices.high is None or prices.low is None:
        raise ValueError("orders need high and low prices, which a market of returns lacks")
    limit = _order_prices(orders.limit, prices, valid, active)
    stop = _order_prices(orders.stop, prices, valid, active)
    o = prices.open.to_numpy(dtype=np.float64)[:, active]
    high = prices.high.to_numpy(dtype=np.float64)[:, active]
    low = prices.low.to_numpy(dtype=np.float64)[:, active]
    market = np.isnan(limit) & np.isnan(stop)
    with np.errstate(invalid="ignore"):
        buy = np.where(
            market | (o <= limit) | (o >= stop),
            o,
            np.where(high >= stop, stop, np.where(low <= limit, limit, np.nan)),
        )
        sell = np.where(
            market | (o >= limit) | (o <= stop),
            o,
            np.where(low <= stop, stop, np.where(high >= limit, limit, np.nan)),
        )
    blind = ~market & ~(np.isfinite(high) & np.isfinite(low))
    return buy, sell, blind


def _levels(
    orders: Orders, prices: Prices, valid: np.ndarray, active: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """The stop-loss and take-profit distances set at close t-1 for day t, NaN where none
    is set, with each day's high and low; None for orders without distances."""
    if orders.stop_loss is None and orders.take_profit is None:
        return None
    assert prices.high is not None and prices.low is not None  # as `_fill_prices` checks
    loss = _order_prices(orders.stop_loss, prices, valid, active)
    profit = _order_prices(orders.take_profit, prices, valid, active)
    high = prices.high.to_numpy(dtype=np.float64)[:, active]
    low = prices.low.to_numpy(dtype=np.float64)[:, active]
    return loss, profit, high, low


def _market_days(
    w: np.ndarray,
    keeps: np.ndarray,
    o: np.ndarray,
    c: np.ndarray,
    fills: tuple[np.ndarray, np.ndarray, np.ndarray],
    levels: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
    night: np.ndarray,
    borrow_rate: np.ndarray,
    rate: float,
    max_leverage: float,
    tol: float,
) -> tuple[np.ndarray, ...]:
    """The step of `_run_orders` for every day at once, as if each were a market day, one
    that trades, whose targets all fill at the open and whose positions reach no stop-loss
    or take-profit, that follows another: the weights it starts from then depend only on the
    previous day's targets and prices.

    Returns those weights, each day's factors and positions, the entry price of each
    position, NaN without `levels`, and the days that are not market days or that a step would
    refuse or end at. Sums run over the tickers in the order the step adds them, so every
    value is the step's to the bit.
    """
    n, k = c.shape
    buy, sell, blind = fills
    target = np.zeros((n, k))
    target[1:] = w[:-1]
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        filled = o == o  # the step's test of a fill at the open
        # A position that does not fill is a zero carrying the sign of the last one filled.
        last = pd.DataFrame(np.where(filled, target, np.nan)).ffill().fillna(0.0).to_numpy()
        now = np.where(filled, target, np.copysign(0.0, last))
        r = np.where(now != 0, c / o - 1, 0.0)
        intraday = np.zeros(n)
        for j in range(k):
            intraday = intraday + np.where(now[:, j] != 0, now[:, j] * r[:, j], 0.0)
        g = 1 + intraday
        d = np.zeros((n, k))
        d[2:] = now[1:-1] * (1 + r[1:-1]) / g[1:-1, None]

        prev = np.empty_like(c)
        prev[1:] = c[:-1]
        prev[0] = np.nan
        on = np.where(d != 0, o / prev - 1, 0.0)
        earned, exposure, fee = np.zeros(n), np.zeros(n), np.zeros(n)
        for j in range(k):
            holding = d[:, j] != 0
            earned = earned + np.where(holding, d[:, j] * on[:, j], 0.0)
            exposure = exposure + np.where(holding, abs(d[:, j]), 0.0)
            fee = fee - np.where(d[:, j] < 0, d[:, j] * borrow_rate[j], 0.0)
        f = 1 + earned + (1 - exposure) * night - fee
        a = d * (1 + on) / f[:, None]
        traded = np.zeros(n)
        for j in range(k):
            traded = traded + np.where(filled[:, j], abs(target[:, j] - a[:, j]), 0.0)
        kept = rate * traded
        before, after = np.zeros(n), np.zeros(n)
        for j in range(k):
            before = before + abs(a[:, j]) / (1 - kept)
            after = after + abs(now[:, j])
        side = target - d
        fill = np.where(side > 0, buy, np.where(side < 0, sell, o))
        other = (
            ((d != 0) & ~np.isfinite(on))
            | ((side != 0) & ((fill != o) | blind))
            | ((target != 0) & ~np.isfinite(o))
            | ((a != 0) & filled & (o / o != 1))
            | ~np.isfinite(a)
            | ((now != 0) & ~np.isfinite(r))
        ).any(axis=1)
        other |= ~(f > 0) | ~np.isfinite(f) | ~(kept < 1) | ~(g > 0)
        other |= after > np.maximum(max_leverage, before) + tol
        entry = np.full((n, k), np.nan)
        if levels is not None:
            loss, profit, high, low = levels
            held = now != 0
            kept_side = ((d > 0) & (now > 0)) | ((d < 0) & (now < 0))
            # Each position is entered at the open of the day it opens or changes side.
            entry = pd.DataFrame(np.where(held & ~kept_side, o, np.nan)).ffill().to_numpy()
            entry = np.where(held, entry, np.nan)
            lower = entry * (1 - np.where(now > 0, loss, profit))
            upper = entry * (1 + np.where(now > 0, profit, loss))
            other |= (
                held
                & ~(np.isnan(loss) & np.isnan(profit))
                & (
                    (np.fmin(o, low) <= lower)
                    | (np.fmax(o, high) >= upper)
                    | ~(np.isfinite(high) & np.isfinite(low))
                )
            ).any(axis=1)
    other |= keeps
    other[0] = False
    return d, f, fee, traded, kept, g, now, entry, other


def _run_orders(
    w: np.ndarray,
    keeps: np.ndarray,
    o: np.ndarray,
    c: np.ndarray,
    at: tuple[np.ndarray, np.ndarray, np.ndarray],
    levels: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
    states: Mapping[int, tuple[list[float], list[float]]],
    night: np.ndarray,
    borrow_rate: np.ndarray,
    rate: float,
    max_leverage: float,
    prices: Prices,
    active: np.ndarray,
) -> tuple[Fills, np.ndarray, np.ndarray, np.ndarray]:
    """The fills, turnover, borrow fees and positions of `run`, a day at a time where an
    order or a level acts, since whether a target fills depends on the weights its order
    starts from.

    A position whose weight at the open was a and that fills at price p was worth
    a(p/o - 1) more at the fill than at the open; it then trades to its target of the
    open's value after costs and earns c/p - 1. A position whose order does not fill keeps
    its shares, so a day whose fills would take gross exposure above `max_leverage` beside
    such a position is refused; on a day in `keeps` every position keeps its shares. With
    `levels`, a position held from the open is sold at its stop-loss or take-profit as
    `Orders` says, paying fees and slippage from the value after the open's trades. A day in
    `states` trades at its open to targets that go on from the entry prices and the tickers
    kept flat given there.
    Runs of market days that follow a market day take their values from `_market_days`;
    the others are stepped in plain floats, since numpy's overhead on a few tickers
    dominates a day.
    """
    n, k = c.shape
    buy, sell, blind = at
    market_d, f_on, borrow, turnover, cost, f_id, held, market_entry, other = _market_days(
        w, keeps, o, c, at, levels, night, borrow_rate, rate, max_leverage, LEVERAGE_TOL
    )
    f_on[0], borrow[0], turnover[0], cost[0], f_id[0] = 1.0, 0.0, 0.0, 0.0, 1.0
    held[0] = 0.0
    fills = Fills(
        open=o,
        close=c,
        fill=o.copy(),  # a market day's fills
        position=held.copy(),
        open_exit=np.zeros((n, k), dtype=np.int8),
        bar_exit=np.zeros((n, k), dtype=np.int8),
        level=np.zeros((n, k)),
        locked=np.zeros((n, k), dtype=np.int8),
        overnight=f_on,
        cost=cost,
        intraday=f_id,
        paid=np.zeros(n),
        borrow_rate=borrow_rate,
        rate=rate,
        columns=active,
    )
    other[list(states)] = True
    # A market day's weights carry the sign of a zero only through a factor above 0.
    grows = (f_id > 0).tolist()
    stops = np.flatnonzero(other).tolist()
    fee_rate, nights = borrow_rate.tolist(), night.tolist()
    tickers = range(k)
    # Each position's entry price, and the side of a position a level sold while its
    # targets keep that side
    entry, out = [math.nan] * k, [0.0] * k

    def missing(j: int, t: int, what: str, lacking: str) -> ValueError:
        return ValueError(
            f"{what} in {prices.close.columns[active[j]]} on "
            f"{prices.close.index[t]:%Y-%m-%d} without {lacking} prices"
        )

    def bounds(t: int, j: int, side: float, price: float) -> tuple[float, float]:
        """The lower and upper level on day t of a position on `side` entered at `price`."""
        assert levels is not None
        loss, profit = levels[0][t, j], levels[1][t, j]
        if side > 0:
            return price * (1 - loss), price * (1 + profit)
        return price * (1 - profit), price * (1 + loss)

    def step(t: int, d: list[float]) -> list[float] | None:
        """Day t from the weights `d` at the previous close; None where the run ends."""
        f_on[t], borrow[t], turnover[t], cost[t], f_id[t] = 1.0, 0.0, 0.0, 0.0, 1.0
        held[t] = 0.0
        op, cl, prev = o[t].tolist(), c[t].tolist(), c[t - 1].tolist()
        target = d.copy() if keeps[t] else w[t - 1].tolist()
        buys, sells, blinds = buy[t].tolist(), sell[t].tolist(), blind[t].tolist()
        on, earned, exposure, fee = [0.0] * k, 0.0, 0.0, 0.0
        for j in tickers:
            if d[j] != 0:
                on[j] = op[j] / prev[j] - 1
                if not math.isfinite(on[j]):
                    raise missing(j, t, "position", "overnight")
                earned += d[j] * on[j]
                exposure += abs(d[j])
                if d[j] < 0:
                    fee -= d[j] * fee_rate[j]
        f = 1 + earned + (1 - exposure) * nights[t] - fee
        f_on[t], borrow[t] = f, fee
        if f <= 0:
            return None
        a, fill, gain, traded = [0.0] * k, [math.nan] * k, [1.0] * k, 0.0
        goals, sold, opened = target.copy(), [math.nan] * k, [False] * k
        taken = t in states
        if taken:
            entry[:], out[:] = states[t]
        for j in tickers:
            a[j] = d[j] * (1 + on[j]) / f
            goal, base = target[j], d[j]
            if levels is not None:
                if taken:
                    lower, upper = bounds(t, j, goal, entry[j])
                    if goal != 0 and (op[j] <= lower or op[j] >= upper):
                        # The open is through a level, where the run taken over sells.
                        out[j], goal, entry[j] = math.copysign(1.0, goal), 0.0, math.nan
                elif base != 0:
                    # A level the open is through sells the position there, unless the
                    # target's own trade sells it at the open, as on a market day.
                    lower, upper = bounds(t, j, base, entry[j])
                    sold_at_open = goal * base <= 0 and (sells[j] if base > 0 else buys[j]) == op[j]
                    if (op[j] <= lower or op[j] >= upper) and not sold_at_open:
                        traded += abs(a[j])
                        out[j] = 1.0 if base > 0 else -1.0
                        stopped = op[j] <= lower if base > 0 else op[j] >= upper
                        fills.open_exit[t, j] = STOP if stopped else TARGET
                        a[j], base, entry[j] = 0.0, 0.0, math.nan
                if out[j] != 0:
                    if goal * out[j] > 0:
                        goal = 0.0
                    elif not keeps[t] and not taken:
                        out[j] = 0.0
                goals[j] = goal
            side = goal - base
            if side > 0:
                fill[j] = buys[j]
            elif side < 0:
                fill[j] = sells[j]
            elif not keeps[t]:
                fill[j] = op[j]
            if side != 0 and blinds[j]:
                raise missing(j, t, "order", "high and low")
            if goal != 0 and not math.isfinite(op[j]):
                raise missing(j, t, "position", "intraday")
            if levels is not None:
                # The position held from the open, after a trade there, and its entry price
                at_open = fill[j] == op[j]
                position = goal if at_open else a[j]
                same = (base > 0 and goal > 0) or (base < 0 and goal < 0)
                price = entry[j] if same or taken or not at_open else op[j]
                lower, upper = bounds(t, j, position, price)
                if position != 0 and (lower == lower or upper == upper):
                    high, low = levels[2][t, j], levels[3][t, j]
                    if not (math.isfinite(high) and math.isfinite(low)):
                        raise missing(j, t, "stop-loss or take-profit", "high and low")
                    loses, gains = low <= lower, high >= upper
                    if position < 0:
                        loses, gains, lower, upper = gains, loses, upper, lower
                    if loses or gains:
                        sold[j] = lower if loses else upper
                        fills.bar_exit[t, j] = STOP if loses else TARGET
                    if sold[j] == sold[j] and not at_open:
                        fill[j] = math.nan  # the order inside the bar comes after the level
                opened[j] = fill[j] == fill[j] and goal != 0 and not same and not taken
            if fill[j] == fill[j]:  # filled
                if a[j] != 0:
                    gain[j] = fill[j] / op[j]
                traded += abs(goals[j] - a[j] * gain[j])
        turnover[t] = traded
        cost[t] = kept = rate * traded
        if kept >= 1:
            return None
        now, intraday, moved, before, after = [0.0] * k, 0.0, 0.0, 0.0, 0.0
        r = [0.0] * k
        for j in tickers:
            filled = fill[j] == fill[j]
            now[j] = goals[j] if filled else a[j] / (1 - kept)
            before += abs(a[j]) / (1 - kept)
            after += abs(now[j])
            if now[j] != 0:
                end = cl[j] if sold[j] != sold[j] else sold[j]
                r[j] = end / (fill[j] if filled else op[j]) - 1
                if not math.isfinite(r[j]):
                    raise missing(j, t, "position", "intraday")
                intraday += now[j] * r[j]
            moved += a[j] * (gain[j] - 1)
        held[t] = fills.position[t] = now
        fills.fill[t] = fill
        if after > max(max_leverage, before) + LEVERAGE_TOL and not taken:
            raise ValueError(
                f"gross exposure above {max_leverage} on {prices.close.index[t]:%Y-%m-%d}, "
                "where an order that did not fill kept a position beside the targets that did"
            )
        f_id[t] = g = 1 + intraday + moved / (1 - kept)
        x = 0.0
        if levels is not None:
            for j in tickers:
                if sold[j] == sold[j] and now[j] != 0:
                    fills.level[t, j] = sold[j]
                    sale = abs(now[j]) * sold[j] / op[j]
                    x += rate * sale
                    turnover[t] += (1 - kept) * sale
                    out[j] = 1.0 if now[j] > 0 else -1.0
                    held[t, j] = now[j] = 0.0
                if now[j] == 0:
                    entry[j] = math.nan
                elif opened[j]:
                    entry[j] = fill[j]
            fills.paid[t], fills.locked[t] = x, out
        if g - x <= 0:
            return None
        return [now[j] * (1 + r[j]) / (g - x) for j in tickers]

    def rejoins(t: int, d: list[float]) -> bool:
        """Whether the weights `d` at close t-1, and the entry prices and exits after it,
        are those of the market days."""
        if np.array(d).tobytes() != market_d[t].tobytes():
            return False
        if levels is None:
            return True
        known = market_entry[t - 1].tolist()
        same = all(x == y or (x != x and y != y) for x, y in zip(entry, known, strict=True))
        return same and not any(out)

    t, d = 1, [0.0] * k
    while t < n:
        # From a market day, every day up to the next other one takes the market values.
        i = bisect.bisect_left(stops, t)
        if i == len(stops):
            break
        t = stops[i]
        d = market_d[t].tolist()
        if levels is not None:
            entry, out = market_entry[t - 1].tolist(), [0.0] * k
        while t < n:
            stepped = step(t, d)
            if stepped is None:
                f_on[t + 1 :], borrow[t + 1 :], turnover[t + 1 :] = 1.0, 0.0, 0.0
                cost[t + 1 :], f_id[t + 1 :], held[t + 1 :] = 0.0, 1.0, 0.0
                return fills, turnover, borrow, held
            d, t = stepped, t + 1
            if t < n and grows[t - 1] and rejoins(t, d):
                break
    return fills, turnover, borrow, held


def _require_prices(
    r: np.ndarray, needed: np.ndarray, prices: Prices, active: np.ndarray, leg: str
) -> None:
    bad = needed & ~np.isfinite(r)
    if bad.any():
        t, j = np.argwhere(bad)[0]
        raise ValueError(
            f"position in {prices.close.columns[active[j]]} on "
            f"{prices.close.index[t]:%Y-%m-%d} without {leg} prices"
        )
