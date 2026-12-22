import re
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import pytest

from backtest_lab.data.macro import Frequency, available_dates
from backtest_lab.engine.backtest import Prices, run
from backtest_lab.strategies import (
    STRATEGIES,
    MarketData,
    MeanReversion,
    MovingAverageCrossover,
    RandomSignal,
    RateRotation,
    Strategy,
    TimeSeriesMomentum,
)
from backtest_lab.strategies.base import LOOKAHEAD_CLOSES
from backtest_lab.validation.search import Grid, run_grid

N = 400
DATES = pd.bdate_range("2022-01-03", periods=N).as_unit("us")


def _macro(series_id: str, values: np.ndarray) -> pd.DataFrame:
    dates = pd.DatetimeIndex(DATES)
    return pd.DataFrame(
        {
            "series": series_id,
            "date": dates,
            "value": values,
            "available_date": available_dates(dates, Frequency.DAILY),
        }
    )


def _market(seed: int = 0) -> MarketData:
    rng = np.random.default_rng(seed)
    close = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0, 0.01, (N, 2)), axis=0)),
        index=DATES,
        columns=["SPY", "IEF"],
    )
    open_ = (close.shift(1) * np.exp(rng.normal(0, 0.003, (N, 2)))).fillna(close)
    spread_path = np.cumsum(rng.normal(0, 0.05, N))
    return MarketData(
        prices=Prices(open=open_, close=close),
        macro={
            "DGS10": _macro("DGS10", 3.0 + spread_path),
            "DGS3MO": _macro("DGS3MO", np.full(N, 3.0)),
        },
    )


def _trend(direction: float) -> MarketData:
    close = pd.DataFrame(
        {"SPY": 100 * np.exp(direction * 0.001 * np.arange(N)), "IEF": 100.0}, index=DATES
    )
    return MarketData(prices=Prices(open=close, close=close))


# Settings that trade more often in 400 rows than some defaults do.
VARIANTS: dict[str, list[dict[str, object]]] = {
    "ma_crossover": [{"fast": 10, "slow": 50}, {"fast": 5, "slow": 20, "allow_short": True}],
    "momentum": [{"lookback": 60}, {"lookback": 20, "allow_short": False}],
    "mean_reversion": [{"lookback": 10, "entry_z": 0.5, "allow_short": False}],
    "rate_rotation": [{"threshold": 0.2, "smoothing": 5}],
    "random_signal": [{"seed": 3}],
}
# Every registered strategy at its defaults, so a new one is covered once it is registered.
CASES: list[Strategy] = [make() for make in STRATEGIES.values()] + [
    STRATEGIES[name](**kwargs) for name, variants in VARIANTS.items() for kwargs in variants
]


class PeekingCrossover(MovingAverageCrossover):
    """Reads the next close: each day gets the weight the crossover reaches a day later."""

    def weights(self, data: MarketData) -> pd.DataFrame:
        honest = super().weights(data)
        return honest.shift(-1).fillna(honest)


def _assert_no_lookahead(strategy: Strategy) -> None:
    """Each day's weights equal the ones computed from the data known that day."""
    data = _market(seed=3)
    full = strategy.weights(data)
    assert np.ptp(full.dropna().to_numpy(), axis=0).any()  # a constant signal would hide a leak
    causal = [strategy.weights(data.known_at(DATES[t])).iloc[-1].to_numpy() for t in range(N)]
    np.testing.assert_array_equal(np.vstack(causal), full.to_numpy())


@pytest.mark.parametrize("strategy", CASES, ids=repr)
def test_warmup_is_the_leading_nan_rows(strategy: Strategy) -> None:
    data = _market()
    weights = strategy.weights(data)
    valid = weights.notna().all(axis=1).to_numpy()
    first = int(np.argmax(valid))
    extra = 1 if isinstance(strategy, RateRotation) else 0  # first rate is published a day later
    assert first == strategy.warmup + extra
    assert valid[first:].all()
    assert run(weights, data.prices).start == DATES[first + 1]


@pytest.mark.parametrize("strategy", CASES, ids=repr)
def test_weights_use_only_data_known_that_day(strategy: Strategy) -> None:
    _assert_no_lookahead(strategy)


@pytest.mark.parametrize("name", STRATEGIES)
def test_no_registered_strategy_holds_shares_over_a_gap_in_its_prices(name: str) -> None:
    # An empty row after the first full one would hold the shares (D066).
    data = _market()
    for column in range(2):
        for gap in (slice(300, 301), slice(300, None)):
            close = data.prices.close.copy()
            close.iloc[gap, column] = np.nan
            cut = replace(data, prices=replace(data.prices, close=close))
            weights = STRATEGIES[name]().weights(cut)
            full = weights.notna().all(axis=1)
            assert full.any() and full[full.idxmax() :].all()


def test_rate_rotation_is_flat_while_a_price_is_missing() -> None:
    data = _market()
    close = data.prices.close.copy()
    close.iloc[300, 0] = np.nan
    weights = RateRotation().weights(replace(data, prices=replace(data.prices, close=close)))
    assert weights.iloc[300].tolist() == [0.0, 0.0]
    assert (weights.drop(index=DATES[300]).sum(axis=1).iloc[5:] == 1.0).all()


def test_a_one_day_peek_is_caught() -> None:
    with pytest.raises(AssertionError):
        _assert_no_lookahead(PeekingCrossover(fast=10, slow=200))


@dataclass(frozen=True)
class AboveAverage:
    """README's strategy without its stop-loss: long while the close is above its average."""

    ticker: str = "SPY"
    days: int = 200

    @property
    def warmup(self) -> int:
        return self.days - 1

    def weights(self, data: MarketData) -> pd.DataFrame:
        close = data.prices.close[self.ticker]
        average = close.rolling(self.days).mean()
        return (close > average).astype(float).where(average.notna()).to_frame(self.ticker)


@dataclass(frozen=True)
class MonthEndAverage:
    """Long while the month's last close is above the average of the last `months` of them,
    spread back over the month with bfill, so each day sees its month's last close."""

    ticker: str = "SPY"
    months: int = 2

    @property
    def warmup(self) -> int:
        return 0

    def weights(self, data: MarketData) -> pd.DataFrame:
        close = data.prices.close[self.ticker]
        last = close.resample("ME").last()
        average = last.rolling(self.months).mean()
        above = (last > average).astype(float).where(average.notna())
        return above.reindex(close.index, method="bfill").to_frame(self.ticker)


@dataclass(frozen=True)
class ExitBeforeTheFall:
    """Long, and flat for good from the close before the first daily fall of more than
    `fall`, so its weights change once after the first close, at a close that only the
    next one reveals."""

    ticker: str = "SPY"
    fall: float = 0.02

    @property
    def warmup(self) -> int:
        return 0

    def weights(self, data: MarketData) -> pd.DataFrame:
        close = data.prices.close[self.ticker]
        falls = close.pct_change().shift(-1) < -self.fall
        return (1.0 - falls.cummax().astype(float)).to_frame(self.ticker)


@dataclass(frozen=True)
class Rebalanced(AboveAverage):
    """AboveAverage at the last close of each `freq` period, held over the period with
    bfill, so each day sees its period's last close; "D" is AboveAverage itself."""

    freq: str = "D"

    def weights(self, data: MarketData) -> pd.DataFrame:
        weights = super().weights(data)
        if self.freq == "D":
            return weights
        return weights.resample(self.freq).last().reindex(weights.index, method="bfill")


@dataclass(frozen=True)
class Leading(AboveAverage):
    """AboveAverage on the close `lead` days later; a lead of 0 is AboveAverage itself."""

    lead: int = 0

    def weights(self, data: MarketData) -> pd.DataFrame:
        close = data.prices.close[self.ticker]
        average = close.rolling(self.days).mean()
        ahead = close.shift(-self.lead).fillna(close)
        return (ahead > average).astype(float).where(average.notna()).to_frame(self.ticker)


def _grid_of(strategy: Strategy) -> Grid:
    """The grid whose one point is `strategy`'s setting."""
    params = dict(vars(strategy))
    name = next(iter(params))
    return Grid.of({name: [params.pop(name)]}, params)


def _peek(strategy: Strategy, data: MarketData, close: pd.Timestamp) -> str:
    """The start of the error for `close`, whose weights must differ when the data end
    there."""
    cut = strategy.weights(data.known_at(close)).iloc[-1]
    full = strategy.weights(data).iloc[DATES.searchsorted(close)]
    assert not np.array_equal(cut.to_numpy(), full.to_numpy(), equal_nan=True)
    return (
        f"{strategy!r} gives other weights at the close of {close:%Y-%m-%d} when the data end"
        f" there: {cut.to_dict()} where all the data give {full.to_dict()}"
    )


@pytest.mark.parametrize("seed", [0, 3])
@pytest.mark.parametrize(
    "strategy", [PeekingCrossover(fast=10, slow=50), MonthEndAverage(months=2)], ids=repr
)
def test_a_search_names_a_close_whose_weights_read_later_data(
    strategy: Strategy, seed: int
) -> None:
    data = _market(seed=seed)
    named = f"{strategy!r} gives other weights at the close of "
    with pytest.raises(ValueError, match=f"^{re.escape(named)}") as info:
        run_grid(type(strategy), _grid_of(strategy), data, processes=1)
    close = pd.Timestamp(str(info.value)[len(named) :][:10])
    assert str(info.value).startswith(_peek(strategy, data, close))


def test_a_search_refuses_weights_that_read_later_data_only_at_their_last_change() -> None:
    strategy, data = ExitBeforeTheFall(), _market(seed=3)
    weights = strategy.weights(data)["SPY"]
    changes = DATES[weights.ne(weights.shift()).to_numpy()]
    assert len(changes) == 2  # the first close, and the exit
    exit_ = changes[-1]
    with pytest.raises(ValueError, match=f"^{re.escape(repr(strategy))}") as info:
        run_grid(ExitBeforeTheFall, _grid_of(strategy), data, processes=1)
    assert str(info.value).startswith(
        f"{strategy!r} gives other weights at the close of {exit_:%Y-%m-%d} when the data end"
        " there: {'SPY': 1.0} where all the data give {'SPY': 0.0}"
    )


@pytest.mark.parametrize(
    ("strategy", "grid"),
    [(Rebalanced, Grid.of({"freq": ["D", "W", "ME"]})), (Leading, Grid.of({"lead": [0, 1, 5]}))],
    ids=["freq", "lead"],
)
def test_a_search_refuses_a_grid_whose_last_setting_reads_later_data(
    strategy: type[AboveAverage], grid: Grid
) -> None:
    last = strategy(**grid.params()[-1])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=f"^{re.escape(repr(last))} gives other weights"):
        run_grid(strategy, grid, _market(seed=3), processes=1)


def _ranged(seed: int) -> MarketData:
    """`_market` with highs and lows around the opens and closes."""
    data = _market(seed=seed)
    o, c = data.prices.open, data.prices.close
    high, low = o.where(o > c, c) * 1.01, o.where(o < c, c) * 0.99
    return replace(data, prices=replace(data.prices, high=high, low=low))


@dataclass(frozen=True)
class RateByObservation(AboveAverage):
    """Long while the 10-year yield is below its level `days` closes earlier, read on the
    date it was observed, a day before it was published."""

    @property
    def warmup(self) -> int:
        return self.days

    def weights(self, data: MarketData) -> pd.DataFrame:
        close = data.prices.close[self.ticker]
        rate = data.macro["DGS10"].set_index("date")["value"].reindex(close.index)
        before = rate.shift(self.days)
        return (rate < before).astype(float).where(before.notna()).to_frame(self.ticker)


@dataclass(frozen=True)
class HighAhead:
    """Long on each close before a day whose high is 1.5% above that close."""

    ticker: str = "SPY"

    @property
    def warmup(self) -> int:
        return 0

    def weights(self, data: MarketData) -> pd.DataFrame:
        assert data.prices.high is not None
        close, high = data.prices.close[self.ticker], data.prices.high[self.ticker]
        return (high.shift(-1) > close * 1.015).astype(float).to_frame(self.ticker)


@dataclass(frozen=True)
class UpperHalf(HighAhead):
    """Long while the close is in the upper half of the day's range."""

    def weights(self, data: MarketData) -> pd.DataFrame:
        assert data.prices.high is not None and data.prices.low is not None
        close = data.prices.close[self.ticker]
        high, low = data.prices.high[self.ticker], data.prices.low[self.ticker]
        return (high - close < close - low).astype(float).to_frame(self.ticker)


@dataclass(frozen=True)
class Nudged(AboveAverage):
    """AboveAverage, 1e-6 lower on each close before a rise."""

    def weights(self, data: MarketData) -> pd.DataFrame:
        close = data.prices.close[self.ticker]
        rise = (close.shift(-1) > close).astype(float)
        return super().weights(data).mul(1 - 1e-6 * rise, axis=0)


@dataclass(frozen=True)
class LateRises(AboveAverage):
    """AboveAverage up to row `start`, then long on each close before a rise."""

    start: int = 300

    def weights(self, data: MarketData) -> pd.DataFrame:
        weights = super().weights(data)[self.ticker]
        close = data.prices.close[self.ticker]
        rise = (close.shift(-1) > close).astype(float)
        return weights.where(np.arange(len(close)) < self.start, rise).to_frame(self.ticker)


@pytest.mark.parametrize(
    "strategy",
    [RateByObservation(days=20), HighAhead(), Nudged(days=20)],
    ids=["macro_by_observation_date", "next_high", "by_1e-6"],
)
def test_a_search_refuses_weights_that_read_later_data_of_any_kind(strategy: Strategy) -> None:
    data = _ranged(seed=3)
    with pytest.raises(ValueError, match=f"^{re.escape(repr(strategy))} gives other weights"):
        run_grid(type(strategy), _grid_of(strategy), data, processes=1)


def test_a_search_refuses_weights_that_read_later_data_only_after_many_changes() -> None:
    strategy, data = LateRises(days=5), _market(seed=3)
    weights = strategy.weights(data)["SPY"].iloc[: strategy.start]
    assert weights.ne(weights.shift()).sum() > LOOKAHEAD_CLOSES
    named = f"{strategy!r} gives other weights at the close of "
    with pytest.raises(ValueError, match=f"^{re.escape(named)}") as info:
        run_grid(LateRises, _grid_of(strategy), data, processes=1)
    assert pd.Timestamp(str(info.value)[len(named) :][:10]) >= DATES[strategy.start]


def test_a_search_runs_a_strategy_that_reads_the_day_s_high_and_low() -> None:
    run_grid(UpperHalf, _grid_of(UpperHalf()), _ranged(seed=3), processes=1)


@pytest.mark.parametrize("strategy", [*CASES, AboveAverage()], ids=repr)
def test_a_search_runs_strategies_that_read_no_later_data(strategy: Strategy) -> None:
    run_grid(type(strategy), _grid_of(strategy), _market(seed=3), processes=1)


@pytest.mark.parametrize("strategy", CASES, ids=repr)
@pytest.mark.parametrize("cut", [80, 350])
def test_weights_are_scale_invariant(strategy: Strategy, cut: int) -> None:
    # Back-adjusting for a later dividend rescales all earlier prices by one factor;
    # weights up to that point must not change. Halving is exact in floating point.
    data = _market(seed=cut)
    t = DATES[cut]
    open_, close = data.prices.open.copy(), data.prices.close.copy()
    open_.loc[:t] *= 0.5
    close.loc[:t] *= 0.5
    rescaled = MarketData(prices=Prices(open=open_, close=close), macro=data.macro)
    pd.testing.assert_frame_equal(
        strategy.weights(data).loc[:t], strategy.weights(rescaled).loc[:t]
    )


def test_macro_as_of_keeps_the_newest_period() -> None:
    data = _market()
    obs = pd.DataFrame(
        {
            "series": "X",
            "date": pd.to_datetime(["2022-08-01", "2022-09-01", "2022-10-01"]).as_unit("us"),
            "value": [1.0, 2.0, 3.0],
            # September is published late, after October.
            "available_date": pd.to_datetime(["2022-09-30", "2022-11-21", "2022-11-15"]).as_unit(
                "us"
            ),
        }
    )
    with_x = MarketData(prices=data.prices, macro={"X": obs})
    s = with_x.macro_as_of("X")
    assert s.loc["2022-11-14"] == 1.0
    assert s.loc["2022-11-15"] == 3.0
    assert s.loc["2022-11-21"] == 3.0


def _treasury(yields: np.ndarray) -> MarketData:
    """`_market` with DGS3MO observed from a week before the first price date."""
    dates = pd.bdate_range(end=DATES[-1], periods=len(yields)).as_unit("us")
    obs = pd.DataFrame(
        {
            "series": "DGS3MO",
            "date": dates,
            "value": yields,
            "available_date": available_dates(dates, Frequency.DAILY),
        }
    )
    return MarketData(prices=_market().prices, macro={"DGS3MO": obs})


def test_flat_capital_compounds_the_rate_published_by_each_close() -> None:
    data = _treasury(np.random.default_rng(1).uniform(0, 6, N + 5))
    returns = run(
        pd.DataFrame(0.0, index=DATES, columns=["SPY"]), data.with_cash_rate("DGS3MO").prices
    ).returns
    obs = data.macro["DGS3MO"]
    # The newest yield published by each close, in percent a year, pays the next night.
    rates = [obs.loc[obs["available_date"] <= d, "value"].iloc[-1] / 100 / 252 for d in DATES]
    np.testing.assert_allclose(returns, rates[:-1], rtol=0, atol=1e-15)
    assert np.prod(1 + returns) - 1 == pytest.approx(
        np.prod(1 + np.array(rates[:-1])) - 1, rel=1e-12
    )


def test_a_rate_published_on_day_t_changes_no_return_up_to_t() -> None:
    data = _treasury(np.random.default_rng(2).uniform(0, 6, N + 5))
    t = DATES[150]
    obs = data.macro["DGS3MO"].copy()
    on_t = obs["available_date"] == t
    assert on_t.sum() == 1
    obs.loc[on_t, "value"] += 1.0
    changed = MarketData(prices=data.prices, macro={"DGS3MO": obs})
    half = pd.DataFrame({"SPY": 0.5, "IEF": 0.0}, index=DATES)
    before = run(half, data.with_cash_rate("DGS3MO").prices).returns
    after = run(half, changed.with_cash_rate("DGS3MO").prices).returns
    pd.testing.assert_series_equal(after.loc[:t], before.loc[:t])
    assert after.loc[t:].iloc[1] != before.loc[t:].iloc[1]  # the night after close t


def test_trend_followers_are_long_in_an_uptrend_and_out_in_a_downtrend() -> None:
    for strategy in (MovingAverageCrossover(fast=10, slow=50), TimeSeriesMomentum(lookback=60)):
        up = strategy.weights(_trend(1.0))["SPY"].dropna()
        down = strategy.weights(_trend(-1.0))["SPY"].dropna()
        assert (up == 1.0).all()
        assert (down <= 0.0).all()
    assert (TimeSeriesMomentum(lookback=60).weights(_trend(-1.0))["SPY"].dropna() == -1.0).all()


def test_mean_reversion_fades_a_spike() -> None:
    close = pd.Series(100.0 + 0.1 * np.sin(np.arange(N)), index=DATES)
    close.iloc[-1] = 110.0
    close.iloc[-30] = 90.0
    frame = pd.DataFrame({"SPY": close})
    data = MarketData(prices=Prices(open=frame, close=frame))
    w = MeanReversion(lookback=20, entry_z=2.0).weights(data)["SPY"]
    assert w.iloc[-1] == -1.0
    assert w.iloc[-30] == 1.0
    assert w.iloc[-10] == 0.0
    assert (
        MeanReversion(lookback=20, entry_z=2.0, allow_short=False).weights(data)["SPY"].iloc[-1]
        == 0.0
    )


def test_rotation_uses_a_rate_only_once_published() -> None:
    data = _market()
    spread = np.where(np.arange(N) < 200, 1.0, -1.0)
    macro = {
        "DGS10": _macro("DGS10", 3.0 + spread),
        "DGS3MO": _macro("DGS3MO", np.full(N, 3.0)),
    }
    w = RateRotation().weights(MarketData(prices=data.prices, macro=macro))
    # The curve inverts in the observation for day 200 (2022-10-10, Columbus Day),
    # which the Fed publishes on 2022-10-12.
    published = macro["DGS10"]["available_date"].iloc[200]
    assert published == pd.Timestamp("2022-10-12")
    assert w.loc[:published].iloc[-2]["SPY"] == 1.0
    assert w.loc[published, "SPY"] == 0.0
    assert w.loc[published, "IEF"] == 1.0


@pytest.mark.parametrize(
    "make",
    [
        lambda: MovingAverageCrossover(fast=20, slow=20),
        lambda: TimeSeriesMomentum(lookback=0),
        lambda: MeanReversion(lookback=1),
        lambda: RateRotation(smoothing=0),
        lambda: RateRotation(risk_off="SPY"),  # would hold one ticker, the inverse
        lambda: RandomSignal(hold=0),
        lambda: RandomSignal(seed=-1),
    ],
)
def test_invalid_parameters_are_rejected(make: object) -> None:
    with pytest.raises(ValueError):
        make()  # type: ignore[operator]


def test_rotation_waits_until_both_assets_trade() -> None:
    data = _market()
    close = data.prices.close.copy()
    open_ = data.prices.open.copy()
    close.loc[DATES[:100], "IEF"] = np.nan
    open_.loc[DATES[:100], "IEF"] = np.nan
    late = MarketData(prices=Prices(open=open_, close=close), macro=data.macro)
    w = RateRotation().weights(late)
    assert w.loc[DATES[:100]].isna().all().all()
    assert run(w, late.prices).start == DATES[101]


def test_random_signal_does_not_depend_on_the_sample_length() -> None:
    data = _market()
    short = MarketData(prices=Prices(open=data.prices.open[:123], close=data.prices.close[:123]))
    strategy = RandomSignal(seed=7, hold=4)
    full = strategy.weights(data)
    pd.testing.assert_frame_equal(strategy.weights(short), full.iloc[:123])
    w = full["SPY"].to_numpy()
    assert set(np.unique(w)) == {-1.0, 1.0}
    assert (w.reshape(-1, 4) == w.reshape(-1, 4)[:, :1]).all()  # one direction per block
