"""Vectorized daily backtest with next-open fills (see D013), and limit and stop orders
filled inside the next bar (D057)."""

import bisect
import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from backtest_lab.engine.metrics import ANNUALIZATION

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
    """Prices that make the targets decided at a close fill inside the next bar (D057).

    Each frame has one row per price date and a column for any ticker; NaN, or a ticker
    without a column, trades at the open. The target of a cell is a buy if it is above the
    weight at that close and a sell if below. A buy limit fills where the bar trades at or
    below it, a buy stop where it trades at or above it, and sells the other way round. The
    fill is at the open when the open already meets either price; otherwise at the stop if
    the bar reaches it and then at the limit, so a limit and a stop on one target are a
    bracket in which the stop counts first. An order that does not fill expires at that
    day's close and the position keeps its shares.
    """

    limit: pd.DataFrame | None = None
    stop: pd.DataFrame | None = None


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
    weights: pd.DataFrame  # positions held from each day's open, or from each fill
    start: pd.Timestamp | None  # first date whose return follows a valid signal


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
    """Raise the ValueError `run` raises for weights or order prices that do not have one
    row per price date and a column only for tickers with prices."""
    _check_frame(weights, prices, "weights")
    for frame in (orders.limit, orders.stop) if orders is not None else ():
        if frame is not None:
            _check_frame(frame, prices, "orders")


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
    fee on their value, a 252nd of the yearly rate (D056). A row with any NaN (warm-up)
    is flat, and tickers without a column have zero weight.

    With `orders`, a target trades at the price where its order fills inside the next bar,
    or not at all (D057).
    """
    check_frames(weights, orders, prices)
    valid = weights.notna().all(axis=1).to_numpy()
    tickers = prices.close.columns
    w_all = weights.reindex(columns=tickers).fillna(0.0).to_numpy(dtype=np.float64, copy=True)
    w_all[~valid] = 0.0
    if (np.abs(w_all).sum(axis=1) > max_leverage + LEVERAGE_TOL).any():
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
        fills = _fill_prices(orders, prices, valid, active)
        f_on, cost, f_id, turnover, borrow, held = _run_orders(
            w, o, c, fills, night, borrow_rate, costs.rate, max_leverage, prices, active
        )
        return _result(f_on, cost, f_id, turnover, borrow, held, valid, prices, active)
    # held[t]: weights traded at the open of day t (the target from close t-1)
    held = np.zeros((n, k))
    held[1:] = w[:-1]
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
        at_open = drifted * (1 + r_on) / f_on[:, None]
    turnover = np.where(f_on > 0, np.abs(held - at_open).sum(axis=1), 0.0)
    cost = costs.rate * turnover
    return _result(f_on, cost, f_id, turnover, borrow, held, valid, prices, active)


def _result(
    f_on: np.ndarray,
    cost: np.ndarray,
    f_id: np.ndarray,
    turnover: np.ndarray,
    borrow: np.ndarray,
    held: np.ndarray,
    valid: np.ndarray,
    prices: Prices,
    active: np.ndarray,
) -> Result:
    """The daily series from each day's overnight factor, cost and intraday factor."""
    tickers = prices.close.columns
    n = len(f_on)
    # A day whose wealth reaches zero or below ends the backtest: -1, then flat.
    ruin = (f_on <= 0) | (1 - cost <= 0) | (f_id <= 0)
    ruin[0] = False
    with np.errstate(invalid="ignore"):
        net = f_on * (1 - cost) * f_id - 1
        gross = f_on * f_id - 1
    if ruin.any():
        day = int(np.argmax(ruin))
        net[day], gross[day] = -1.0, max(min(gross[day], 0.0), -1.0)
        net[day + 1 :] = gross[day + 1 :] = 0.0
        turnover[day + 1 :] = cost[day + 1 :] = borrow[day + 1 :] = 0.0
        held[day + 1 :] = 0.0

    held_all = np.zeros((n, len(tickers)))
    held_all[:, active] = held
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


def _market_days(
    w: np.ndarray,
    o: np.ndarray,
    c: np.ndarray,
    fills: tuple[np.ndarray, np.ndarray, np.ndarray],
    night: np.ndarray,
    borrow_rate: np.ndarray,
    rate: float,
    max_leverage: float,
    tol: float,
) -> tuple[np.ndarray, ...]:
    """The step of `_run_orders` for every day at once, as if each were a market day, one
    whose targets all fill at the open, that follows another: the weights it starts from
    then depend only on the previous day's targets and prices.

    Returns those weights, each day's factors and positions, and the days that are not
    market days or that a step would refuse or end at. Sums run over the tickers in the
    order the step adds them, so every value is the step's to the bit.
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
    other[0] = False
    return d, f, fee, traded, kept, g, now, other


def _run_orders(
    w: np.ndarray,
    o: np.ndarray,
    c: np.ndarray,
    fills: tuple[np.ndarray, np.ndarray, np.ndarray],
    night: np.ndarray,
    borrow_rate: np.ndarray,
    rate: float,
    max_leverage: float,
    prices: Prices,
    active: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The factors of `run`, a day at a time where an order acts, since whether a target
    fills depends on the weights its order starts from.

    A position whose weight at the open was a and that fills at price p was worth
    a(p/o - 1) more at the fill than at the open; it then trades to its target of the
    open's value after costs and earns c/p - 1. A position whose order does not fill keeps
    its shares, so a day whose fills would take gross exposure above `max_leverage` beside
    such a position is refused. Runs of market days that follow a market day take their
    values from `_market_days`; the others are stepped in plain floats, since numpy's
    overhead on a few tickers dominates a day.
    """
    n, k = c.shape
    buy, sell, blind = fills
    market_d, f_on, borrow, turnover, cost, f_id, held, other = _market_days(
        w, o, c, fills, night, borrow_rate, rate, max_leverage, LEVERAGE_TOL
    )
    f_on[0], borrow[0], turnover[0], cost[0], f_id[0] = 1.0, 0.0, 0.0, 0.0, 1.0
    held[0] = 0.0
    # A market day's weights carry the sign of a zero only through a factor above 0.
    grows = (f_id > 0).tolist()
    stops = np.flatnonzero(other).tolist()
    fee_rate, nights = borrow_rate.tolist(), night.tolist()
    tickers = range(k)

    def missing(j: int, t: int, what: str, lacking: str) -> ValueError:
        return ValueError(
            f"{what} in {prices.close.columns[active[j]]} on "
            f"{prices.close.index[t]:%Y-%m-%d} without {lacking} prices"
        )

    def step(t: int, d: list[float]) -> list[float] | None:
        """Day t from the weights `d` at the previous close; None where the run ends."""
        f_on[t], borrow[t], turnover[t], cost[t], f_id[t] = 1.0, 0.0, 0.0, 0.0, 1.0
        held[t] = 0.0
        op, cl, prev = o[t].tolist(), c[t].tolist(), c[t - 1].tolist()
        target = w[t - 1].tolist()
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
        for j in tickers:
            a[j] = d[j] * (1 + on[j]) / f
            side = target[j] - d[j]
            if side > 0:
                fill[j] = buys[j]
            elif side < 0:
                fill[j] = sells[j]
            else:
                fill[j] = op[j]
            if side != 0 and blinds[j]:
                raise missing(j, t, "order", "high and low")
            if target[j] != 0 and not math.isfinite(op[j]):
                raise missing(j, t, "position", "intraday")
            if fill[j] == fill[j]:  # filled
                if a[j] != 0:
                    gain[j] = fill[j] / op[j]
                traded += abs(target[j] - a[j] * gain[j])
        turnover[t] = traded
        cost[t] = kept = rate * traded
        if kept >= 1:
            return None
        now, intraday, moved, before, after = [0.0] * k, 0.0, 0.0, 0.0, 0.0
        r = [0.0] * k
        for j in tickers:
            filled = fill[j] == fill[j]
            now[j] = target[j] if filled else a[j] / (1 - kept)
            before += abs(a[j]) / (1 - kept)
            after += abs(now[j])
            if now[j] != 0:
                r[j] = cl[j] / (fill[j] if filled else op[j]) - 1
                if not math.isfinite(r[j]):
                    raise missing(j, t, "position", "intraday")
                intraday += now[j] * r[j]
            moved += a[j] * (gain[j] - 1)
        held[t] = now
        if after > max(max_leverage, before) + LEVERAGE_TOL:
            raise ValueError(
                f"gross exposure above {max_leverage} on {prices.close.index[t]:%Y-%m-%d}, "
                "where an order that did not fill kept a position beside the targets that did"
            )
        f_id[t] = g = 1 + intraday + moved / (1 - kept)
        if g <= 0:
            return None
        return [now[j] * (1 + r[j]) / g for j in tickers]

    t, d = 1, [0.0] * k
    while t < n:
        # From a market day, every day up to the next other one takes the market values.
        i = bisect.bisect_left(stops, t)
        if i == len(stops):
            break
        t = stops[i]
        d = market_d[t].tolist()
        while t < n:
            stepped = step(t, d)
            if stepped is None:
                f_on[t + 1 :], borrow[t + 1 :], turnover[t + 1 :] = 1.0, 0.0, 0.0
                cost[t + 1 :], f_id[t + 1 :], held[t + 1 :] = 0.0, 1.0, 0.0
                return f_on, cost, f_id, turnover, borrow, held
            d, t = stepped, t + 1
            if t < n and grows[t - 1] and np.array(d).tobytes() == market_d[t].tobytes():
                break
    return f_on, cost, f_id, turnover, borrow, held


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
