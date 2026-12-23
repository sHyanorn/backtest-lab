"""Strategy interface."""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Literal, Protocol, runtime_checkable

import numpy as np
import pandas as pd

from backtest_lab.engine.backtest import Costs, Orders, Prices, Result, check_frames, run

# The most closes at which a setting is recomputed on the data known then (D064)
LOOKAHEAD_CLOSES = 20

# dataclass field metadata keys
SYMBOL = "symbol"  # what a string parameter names
CATEGORICAL = "categorical"  # a number whose order means nothing (D019)


def ticker_field(default: str) -> str:
    """A strategy field that names a ticker."""
    value: str = field(default=default, metadata={SYMBOL: "ticker"})
    return value


def series_field(default: str) -> str:
    """A strategy field that names a macro series."""
    value: str = field(default=default, metadata={SYMBOL: "series"})
    return value


def categorical_field(default: int) -> int:
    """A numeric strategy field whose neighbouring values are unrelated, such as a seed."""
    value: int = field(default=default, metadata={CATEGORICAL: True})
    return value


@dataclass(frozen=True)
class MarketData:
    prices: Prices
    # Macro series by id, with columns date, value, available_date (D010).
    macro: Mapping[str, pd.DataFrame] = field(default_factory=dict)

    def macro_as_of(self, series_id: str) -> pd.Series:
        """Newest observation whose available_date is on or before each price date."""
        from backtest_lab.data.macro import published  # loads yfinance and DuckDB

        newest = published(self.macro[series_id], pd.DatetimeIndex(self.prices.close.index))
        return newest["value"].rename(series_id)

    def known_at(self, date: pd.Timestamp) -> "MarketData":
        """These data as known at the close of `date`: the prices up to it and the macro
        observations available by it (D010)."""
        p = self.prices
        cash = p.cash_rate.loc[:date] if isinstance(p.cash_rate, pd.Series) else p.cash_rate
        prices = replace(
            p,
            open=p.open.loc[:date],
            close=p.close.loc[:date],
            cash_rate=cash,
            high=None if p.high is None else p.high.loc[:date],
            low=None if p.low is None else p.low.loc[:date],
        )
        macro = {sid: df[df["available_date"] <= date] for sid, df in self.macro.items()}
        return MarketData(prices=prices, macro=macro)

    def with_cash_rate(self, rate: float | Literal["DGS3MO"]) -> "MarketData":
        """These data with capital outside positions earning `rate` (D051, D052): a daily
        rate, or "DGS3MO" for the 3-month Treasury yield published by each close."""
        if not isinstance(rate, str):
            return replace(self, prices=replace(self.prices, cash_rate=rate))
        if rate not in self.macro:
            raise ValueError(f"no macro data for {rate!r}")
        from backtest_lab.data.macro import cash_rate  # loads yfinance and DuckDB

        rates = cash_rate(rate, self.macro[rate], pd.DatetimeIndex(self.prices.close.index))
        return replace(self, prices=replace(self.prices, cash_rate=rates))


class Strategy(Protocol):
    """Maps market data to target weights decided at each close.

    Rows inside the warm-up are NaN. After the first full row, a row that is NaN in every
    column holds the shares, so a monthly rebalance states its targets once a month (D066):
    on the first close of a month, which is known at that close, since the prices alone do
    not tell that a close is the month's last. Signals must be scale-invariant in prices,
    since back-adjustment rescales history (D013). A strategy may also state limit and
    stop prices for its targets with an `orders` method (`Ordering`, D057).
    """

    @property
    def warmup(self) -> int:
        """Rows of history needed before the first signal.

        Listings and publication lags can delay the first signal further; align
        trials on `Result.start`, which accounts for both.
        """
        ...

    def weights(self, data: MarketData) -> pd.DataFrame: ...


@runtime_checkable
class Ordering(Protocol):
    """A strategy whose targets fill at limit and stop prices (D057), or whose positions
    exit at a stop-loss or take-profit distance from their entry price (D065).

    The prices of a close are set from data up to that close and, like signals, as
    multiples of adjusted prices, since back-adjustment rescales history (D013).
    """

    def orders(self, data: MarketData) -> Orders: ...


def flat_without_signal(weights: pd.DataFrame) -> pd.DataFrame:
    """`weights` with 0 in the rows after the first full one that lack a signal, such as
    those of a gap in the prices, which would hold the shares if empty (D066)."""
    lacks = weights.isna().any(axis=1)
    return weights.mask(lacks & (~lacks).cummax(), 0.0, axis=0)


def strategy_orders(strategy: object, data: MarketData) -> Orders | None:
    """The strategy's orders, or None for one that trades at the open."""
    return strategy.orders(data) if isinstance(strategy, Ordering) else None


def run_strategy(strategy: Strategy, data: MarketData, costs: Costs) -> Result:
    """Backtest of `strategy` on `data`, with its orders if it states any."""
    orders = strategy_orders(strategy, data)
    return run(strategy.weights(data), data.prices, costs, orders=orders)


def _outputs(strategy: Strategy, data: MarketData) -> dict[str, pd.DataFrame | None]:
    """The strategy's weights and its orders' frames, None where it states none, checked
    as a backtest checks them."""
    weights = strategy.weights(data)
    orders = strategy_orders(strategy, data)
    check_frames(weights, orders, data.prices)
    orders = orders or Orders()
    return {
        "weights": weights,
        "limit prices": orders.limit,
        "stop prices": orders.stop,
        "stop-loss distances": orders.stop_loss,
        "take-profit distances": orders.take_profit,
    }


def _row(frame: pd.DataFrame | None, i: int) -> pd.Series:
    """Row `i` as floats; empty for a frame that is None."""
    return pd.Series(dtype=np.float64) if frame is None else frame.iloc[i].astype(np.float64)


def check_no_lookahead(strategy: Strategy, data: MarketData) -> None:
    """Raise ValueError if the weights or order prices of a close change when the data end
    there. Checked at up to LOOKAHEAD_CLOSES closes at which the weights or an order price
    change, spread from the first such close to the last, so a strategy must also give the
    same results each time it runs (D064).
    """
    full = _outputs(strategy, data)
    weights = full["weights"]
    assert weights is not None
    changed = np.zeros(len(weights), dtype=bool)
    for frame in full.values():
        if frame is not None:
            v = frame.to_numpy(dtype=np.float64)
            before = np.vstack([np.full((1, v.shape[1]), np.nan), v[:-1]])
            changed |= ((v != before) & ~(np.isnan(v) & np.isnan(before))).any(axis=1)
    changes = np.flatnonzero(changed)
    picks = np.linspace(0, len(changes) - 1, min(len(changes), LOOKAHEAD_CLOSES)).round()
    for i in changes[picks.astype(int)]:
        date = weights.index[i]
        cut = _outputs(strategy, data.known_at(date))
        for what, frame in full.items():
            known, given = _row(cut[what], -1), _row(frame, i)
            if not (
                known.index.equals(given.index)
                and np.array_equal(known.to_numpy(), given.to_numpy(), equal_nan=True)
            ):
                raise ValueError(
                    f"{strategy!r} gives other {what} at the close of {date:%Y-%m-%d} when the"
                    f" data end there: {known.to_dict()} where all the data give"
                    f" {given.to_dict()}. Each close's {what} must come from the data up to it,"
                    " and the same data must give the same results (D064)"
                )
