"""Vectorized daily backtest with next-open fills (see D013)."""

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
    named after its source, which trials and reports record (D052).
    """

    open: pd.DataFrame
    close: pd.DataFrame
    cash_rate: float | pd.Series = 0.0

    def __post_init__(self) -> None:
        if not (
            self.open.index.equals(self.close.index)
            and self.open.columns.equals(self.close.columns)
        ):
            raise ValueError("open and close must share index and columns")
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
        cls, open_: pd.DataFrame, close: pd.DataFrame, adj_close: pd.DataFrame
    ) -> "Prices":
        """Apply the close's adjustment factor to the open of the same day."""
        return cls(open=open_ * (adj_close / close), close=adj_close)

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
    weights: pd.DataFrame  # positions held from each day's open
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


def _check_weights(weights: pd.DataFrame, prices: Prices) -> None:
    unknown = weights.columns.difference(prices.close.columns)
    if len(unknown):
        raise ValueError(f"no prices for {list(unknown)}")
    if not weights.index.equals(prices.close.index):
        raise ValueError("weights must have one row per price date")


def run(
    weights: pd.DataFrame,
    prices: Prices,
    costs: Costs = Costs(),  # noqa: B008 (immutable)
    *,
    max_leverage: float = 1.0,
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
    """
    _check_weights(weights, prices)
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
