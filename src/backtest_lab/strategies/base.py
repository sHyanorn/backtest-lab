"""Strategy interface."""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Literal, Protocol

import pandas as pd

from backtest_lab.data.macro import cash_rate, published
from backtest_lab.engine.backtest import Prices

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
        newest = published(self.macro[series_id], pd.DatetimeIndex(self.prices.close.index))
        return newest["value"].rename(series_id)

    def with_cash_rate(self, rate: float | Literal["DGS3MO"]) -> "MarketData":
        """These data with capital outside positions earning `rate` (D051, D052): a daily
        rate, or "DGS3MO" for the 3-month Treasury yield published by each close."""
        if not isinstance(rate, str):
            return replace(self, prices=replace(self.prices, cash_rate=rate))
        if rate not in self.macro:
            raise ValueError(f"no macro data for {rate!r}")
        rates = cash_rate(rate, self.macro[rate], pd.DatetimeIndex(self.prices.close.index))
        return replace(self, prices=replace(self.prices, cash_rate=rates))


class Strategy(Protocol):
    """Maps market data to target weights decided at each close.

    Rows inside the warm-up are NaN. Signals must be scale-invariant in prices,
    since back-adjustment rescales history (D013).
    """

    @property
    def warmup(self) -> int:
        """Rows of history needed before the first signal.

        Listings and publication lags can delay the first signal further; align
        trials on `Result.start`, which accounts for both.
        """
        ...

    def weights(self, data: MarketData) -> pd.DataFrame: ...
