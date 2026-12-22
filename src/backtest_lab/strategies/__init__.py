"""Example strategies."""

from collections.abc import Callable, Mapping
from types import MappingProxyType

from backtest_lab.strategies.base import (
    MarketData,
    Ordering,
    Strategy,
    check_no_lookahead,
    run_strategy,
    strategy_orders,
)
from backtest_lab.strategies.ma_crossover import MovingAverageCrossover
from backtest_lab.strategies.mean_reversion import MeanReversion
from backtest_lab.strategies.momentum import TimeSeriesMomentum
from backtest_lab.strategies.random_signal import RandomSignal
from backtest_lab.strategies.rate_rotation import RateRotation

# Registry by name, used to serialize trials and to list strategies.
STRATEGIES: Mapping[str, Callable[..., Strategy]] = MappingProxyType(
    {
        "ma_crossover": MovingAverageCrossover,
        "mean_reversion": MeanReversion,
        "momentum": TimeSeriesMomentum,
        "random_signal": RandomSignal,
        "rate_rotation": RateRotation,
    }
)

# A registered strategy's name, or a strategy class written like the registered ones (D049).
type StrategyRef = str | Callable[..., Strategy]


def strategy_class(strategy: StrategyRef) -> Callable[..., Strategy]:
    """The registered class of a name, or the class given."""
    if not isinstance(strategy, str):
        return strategy
    if strategy not in STRATEGIES:
        raise ValueError(
            f"unknown strategy {strategy!r}; a strategy of your own is given as its class: "
            "for saved trials, pass the class to load"
        )
    return STRATEGIES[strategy]


def strategy_name(strategy: StrategyRef) -> str:
    """The registry name, or the class name, that stored trials and reports record."""
    return strategy if isinstance(strategy, str) else strategy.__name__


__all__ = [
    "STRATEGIES",
    "MarketData",
    "MeanReversion",
    "MovingAverageCrossover",
    "Ordering",
    "RandomSignal",
    "RateRotation",
    "Strategy",
    "StrategyRef",
    "TimeSeriesMomentum",
    "check_no_lookahead",
    "run_strategy",
    "strategy_class",
    "strategy_name",
    "strategy_orders",
]
