"""Reports on the returns of any backtester (D075, D076)."""

import importlib.util
import json
import re
import warnings
from collections.abc import Callable
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
import pytest

from backtest_lab.engine.metrics import summarize
from backtest_lab.validation import report_schema as rs
from backtest_lab.validation.report import build_report, buy_and_hold
from backtest_lab.validation.returns import read_grid, read_returns, report_returns
from backtest_lab.validation.search import Grid, Trials, run_grid
from backtest_lab.validation.snooping import compare
from tests.factories import synthetic_market

DAYS = 1600
DATES = pd.bdate_range("2010-01-04", periods=DAYS).as_unit("us")  # as files are read
GRIDS = {
    "ma_crossover": Grid.of(
        {"fast": [5, 10, 20], "slow": [40, 60, 100], "allow_short": [False, True]}
    ),
    "momentum": Grid.of({"lookback": [42, 63, 84, 105], "allow_short": [False, True]}),
    "random_signal": Grid.of({"seed": list(range(12))}, {"hold": 5}),
}


def _returns(n: int = 3, scale: float = 0.01, seed: int = 0) -> pd.DataFrame:
    """Daily returns with fat tails and a standard deviation of `scale` in columns a, b, ..."""
    moves = np.random.default_rng(seed).standard_t(4, (DAYS, n)) / np.sqrt(2)
    return pd.DataFrame(scale * moves.clip(-8, 8), DATES, list("abcdefghijklmnop")[:n])


def _names(trials: Trials) -> list[str]:
    return [",".join(f"{k}={v}" for k, v in params.items()) for params in trials.params]


@cache
def _both(strategy: str) -> tuple[rs.Report, rs.Report]:
    """The engine's report of a grid and the one of its returns, through a CSV file."""
    data = synthetic_market(n=1900, seed=3, drift=0.0003)
    trials = run_grid(strategy, GRIDS[strategy], data, processes=1)
    frame = trials.returns.set_axis(_names(trials), axis=1)
    frame["SPY"] = buy_and_hold("SPY", data, trials.costs)
    return build_report(trials, data, "SPY"), report_returns(frame, "SPY")


def _numbers(value: Any, path: str = "") -> dict[str, Any]:
    """Every value of a report but its sentences, by its place."""
    if isinstance(value, dict):
        items = [(f"{path}.{k}", v) for k, v in value.items() if not k.endswith("summary")]
    elif isinstance(value, list):
        items = [(f"{path}[{i}]", v) for i, v in enumerate(value)]
    else:
        return {path: value}
    return {k: v for name, item in items for k, v in _numbers(item, name).items()}


# What prices, costs or the strategy decide, and the p-values that build_report leaves out
ELSEWHERE = (
    ".schema_version",
    ".strategy.name",
    ".strategy.fixed",
    ".strategy.grid.hold",
    ".selected.params.hold",
    ".checks.holdout.details.params.hold",
    ".costs",
    ".cash_rate",
    ".benchmark.name",
    ".benchmark.p_values",
)


@pytest.mark.parametrize("strategy", GRIDS)
def test_a_grid_of_the_engine_gives_the_same_report_from_its_returns(strategy: str) -> None:
    engine, own = (_numbers(json.loads(r.model_dump_json())) for r in _both(strategy))
    differ = {k for k in engine.keys() | own.keys() if engine.get(k, "-") != own.get(k, "-")}
    differ = {k for k in differ if not k.startswith(ELSEWHERE)}
    # The engine trades the switches between settings, which moves only what comes after them.
    assert all(re.fullmatch(r"\.checks\.walk_forward\..*(oos_\w+|efficiency)", k) for k in differ)
    for key in differ:
        assert own[key] == pytest.approx(engine[key], abs=0.05), key
    assert len(engine) > 2000


def test_the_file_keeps_every_bit_of_the_returns(tmp_path: Path) -> None:
    frame = _returns()
    frame.to_csv(tmp_path / "returns.csv", index_label="date")
    pd.testing.assert_frame_equal(
        read_returns(tmp_path / "returns.csv"), frame, check_exact=True, check_freq=False
    )


# Known answers, on the simulated searches of docs/pass_rates.py


@cache
def _pass_rates() -> ModuleType:
    path = Path(__file__).parents[2] / "docs" / "pass_rates.py"
    spec = importlib.util.spec_from_file_location("pass_rates", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@cache
def _search(edge: float) -> rs.Report:
    """The report of 50 settings over ten years, one signal of 25 with `edge`."""
    simulation = _pass_rates()
    grid = simulation.grid("mined", 1001)
    data = simulation.market(1001, 10 * 252 + 3, edge)
    trials = run_grid(simulation.SignOfSignal, grid, data, processes=1)
    names = [f"signal {p['k']} over {p['span']}" for p in trials.params]
    frame = trials.returns.set_axis(names, axis=1)
    frame["XYZ"] = buy_and_hold("XYZ", data, trials.costs)
    return report_returns(frame, "XYZ")


def test_a_planted_edge_passes_and_beats_the_benchmark() -> None:
    report = _search(_pass_rates().EDGES["mined"][-1])  # a true Sharpe ratio of 3
    assert report.overall.verdict == "green"
    assert report.selected.params["setting"] in ("signal 0 over 1", "signal 0 over 3")
    assert report.selected.metrics.sharpe == pytest.approx(3.0, abs=0.5)
    assert isinstance(report.benchmark, rs.TestedBenchmark)
    assert report.benchmark.p_values.sharpe_difference < 0.01


def test_a_winner_by_luck_fails() -> None:
    report = _search(0.0)
    sharpe = report.selected.metrics.sharpe
    assert sharpe is not None and sharpe > 0.5  # the best of 50 settings without skill
    assert report.overall.verdict == "red"
    assert report.checks.deflated_sharpe.verdict == "red"
    assert isinstance(report.benchmark, rs.TestedBenchmark)
    assert report.benchmark.p_values.sharpe_difference > 0.05


# The parameters in the names (point 3)


def test_names_on_a_full_grid_are_read_in_any_order() -> None:
    names = [
        f"slow={s}, fast={f},short={b}" for b in (True, False) for s in (100, 50) for f in (2, 1.5)
    ]
    grid, order = read_grid(names)
    assert grid == Grid.of({"slow": [50, 100], "fast": [1.5, 2], "short": [True, False]})
    assert [names[i] for i in order] == [
        f"slow={p['slow']}, fast={p['fast']},short={p['short']}" for p in grid.params()
    ]


@pytest.mark.parametrize(
    "names",
    [
        ["sma 10", "sma 20"],
        ["fast=1,slow=5", "fast=2,slow=5", "fast=1,slow=6"],  # no fast=2,slow=6
        ["fast=1", "fast=2", "slow=1"],
        ["fast=1", "fast=2", "hold"],
        ["fast=1", "fast=1.0"],
        ["fast=1,fast=2", "fast=1,fast=3"],
    ],
)
def test_other_names_are_one_axis_of_settings(names: list[str]) -> None:
    assert read_grid(names) == (Grid.of({"setting": names}), list(range(len(names))))


def test_sensitivity_is_judged_on_the_grid_the_names_make() -> None:
    frame = _returns(3).add(0.0005)
    named = report_returns(frame.set_axis(["days=30", "days=10", "days=20"], axis=1))
    check = named.checks.sensitivity
    assert check is not None and check.details.heatmap is not None
    assert check.details.heatmap.x == rs.Axis(name="days", values=[10, 20, 30])
    sharpes = [summarize(frame[c])["sharpe"] for c in ("b", "c", "a")]
    assert check.details.heatmap.sharpe[0] == pytest.approx(sharpes)


@pytest.mark.parametrize("names", [["x", "y", "z"], ["by=rsi", "by=macd", "by=trend"]])
def test_without_a_number_to_vary_seven_checks_are_judged(names: list[str]) -> None:
    drift = np.linspace(0.0008, 0.001, 3)
    report = report_returns(_returns(3).add(drift).set_axis(names, axis=1))
    assert report.checks.sensitivity is None
    assert "of 7" in report.overall.summary
    assert "Parameter sensitivity" not in report.overall.summary


# The benchmark (points 6 and 7)


def test_the_benchmark_is_no_setting_and_gives_the_p_values() -> None:
    frame = _returns(4)
    report = report_returns(frame, "b")
    assert report.strategy.grid == {"setting": ["a", "c", "d"]}
    x = frame[["a", "c", "d"]].to_numpy()
    tests = compare(x, frame["b"].to_numpy(), mean_block=10, reps=10_000, seed=0)
    assert isinstance(report.benchmark, rs.TestedBenchmark)
    assert report.benchmark.p_values.model_dump() == {
        str(k): t.spa.consistent for k, t in tests.items()
    }
    assert report.benchmark.metrics.model_dump() == pytest.approx(summarize(frame["b"]))
    assert report.overall.benchmark_summary is not None
    assert "for b, and its annual return" in report.overall.benchmark_summary


@pytest.mark.parametrize("name", ["SPY", "buy_and_hold", "Buy & Hold", "S&P 500", "^GSPC", "hold"])
def test_a_setting_with_the_name_of_a_benchmark_is_noted(name: str) -> None:
    frame = _returns().set_axis(["hold=5", "spy fast", name], axis=1)
    with pytest.warns(UserWarning) as notes:
        report_returns(frame)
    (note,) = notes
    assert str(note.message).startswith(f"column {name!r} is read as a setting of the strategy;")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        report_returns(frame, name)


def test_without_a_benchmark_there_is_no_comparison() -> None:
    report = report_returns(_returns())
    assert report.benchmark is None and report.series.benchmark is None
    assert report.overall.benchmark_summary is None
    assert report.costs is None and report.cash_rate is None
    assert report.schema_version == "1.4"
    assert rs.Report.model_validate_json(report.model_dump_json()) == report


@pytest.mark.parametrize(
    ("benchmark", "text"),
    [("m", "the p-values against m tell more."), (None, "p-values against a benchmark would tell")],
)
def test_pbo_alone_points_to_the_p_values_of_this_report(benchmark: str | None, text: str) -> None:
    # Settings of one true Sharpe ratio of about 4.8, so only the pick between them is luck
    frame = _returns(14, seed=2).add(0.003)
    frame["m"] = _returns(1, seed=9)["a"]
    report = report_returns(frame if benchmark else frame.drop(columns="m"), benchmark)
    assert report.checks.pbo.verdict == "red"
    assert text in report.overall.summary
    assert "docs/GUIDE.md" not in report.overall.summary


def test_the_days_are_those_all_columns_share() -> None:
    frame = _returns(4)
    frame.iloc[:30, 1] = np.nan
    frame.iloc[:7, 3] = np.nan
    report = report_returns(frame, "d")
    assert (report.sample.start, report.sample.n_days) == (DATES[30].date(), DAYS - 30)
    assert report == report_returns(frame.iloc[30:], "d")
    # A benchmark from pct_change() has no first return
    late = _returns(3)
    late.iloc[0, 2] = np.nan
    assert report_returns(late, "c").sample.n_days == DAYS - 1


# Sentences (points 2 and 8)


def test_the_report_says_what_the_returns_cannot_tell() -> None:
    checks = report_returns(_returns()).checks
    switch = "The cost of a switch from one setting to the next is not in these returns"
    assert checks.walk_forward.summary.count(switch) == 1
    counted = "The 3 settings are the columns given; others tried are not counted."
    assert checks.pbo.summary.endswith(counted)
    assert checks.deflated_sharpe.summary.endswith(counted)


def test_a_winner_that_never_trades_has_no_sharpe_ratio_to_keep() -> None:
    frame = _returns().sub(0.003).assign(c=0.0)
    holdout = report_returns(frame).checks.holdout
    assert holdout.verdict == "red" and holdout.details.params == {"setting": "c"}
    assert holdout.summary == (
        "Picked on the first 70% of the history, the best setting had the same return on every "
        "day of it, so it has no Sharpe ratio to keep over the remaining 1.9 years."
    )


# Units (point 4), at the scale of real instruments


@pytest.mark.parametrize(
    ("kind", "scale"),
    [("a bond fund", 0.0025), ("a fund", 0.01), ("bitcoin", 0.037), ("a 3x ETF", 0.045)],
)
def test_percent_and_equity_are_told_from_returns(kind: str, scale: float) -> None:
    returns = _returns(3, scale).clip(lower=-0.4)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "the daily moves")
        report = report_returns(returns)
        with pytest.raises(ValueError, match="add --percent"):
            report_returns(returns * 100)
        for start in (1.0, 100.0, 10_000.0):
            with pytest.raises(
                ValueError, match="column 'a' stays near its value of the day before"
            ):
                report_returns(start * (1 + returns).cumprod())
    assert report.selected.metrics.model_dump() == pytest.approx(
        summarize(returns[report.selected.params["setting"]])
    )


def test_percent_without_a_loss_of_one_is_told_by_its_size() -> None:
    calm = (_returns(3, 0.0018) * 100).clip(lower=-0.9)  # 2.9% a year, no day of -1
    with pytest.raises(ValueError, match=r"average \d+\.\d%, too much .* add --percent"):
        report_returns(calm)
    assert report_returns(calm, percent=True).sample.n_days == DAYS


HOLDS = (
    "; a file holds returns as fractions, or in percent with --percent, or the value of an account "
    "with --equity; add 1 to a running return from 0, or 100 in percent, and take 1 from growth "
    "factors"
)
STEADY = "stays near its value of the day before, as an account, a running return or interest does"
UNSTEADY = "stays near 1 or 100 without a trend, as growth factors do"
JUMPS = "jumps from day to day, as growth factors do and an account does not"


@pytest.mark.parametrize(
    ("kind", "said"),
    [
        ("running return", {"": STEADY, "percent": STEADY}),
        ("growth factors", {"": UNSTEADY, "percent": UNSTEADY, "equity": JUMPS}),
        ("interest in percent", {"": STEADY}),
        ("growth factors of 100", {"": UNSTEADY, "percent": UNSTEADY, "equity": JUMPS}),
    ],
)
def test_no_option_makes_a_report_of_values_it_does_not_fit(
    kind: str, said: dict[str, str]
) -> None:
    returns = _returns(3)
    interest = 0.01 + 0.004 * np.sin(np.linspace(0, 9, DAYS))
    values = {
        "running return": ((1 + returns + 0.002).cumprod() - 1)[60:],
        "growth factors": 1 + returns,
        "interest in percent": 0.02 * returns.add(interest * 50, axis=0),
        "growth factors of 100": 100 * (1 + returns),
    }[kind]
    for option, looks in said.items():
        with pytest.raises(ValueError) as error:
            report_returns(values, percent=option == "percent", equity=option == "equity")
        first, last = (f"{values['a'].iloc[i]:g}" for i in (0, -1))
        shown = f", with {first} on the first day and {last} on the last"
        assert str(error.value) == f"column 'a' {looks}{shown}{HOLDS}"


def _account(start: float = 1.0, drift: float = 0.0) -> pd.DataFrame:
    return start * (1 + _returns(4).add(drift)).cumprod()


@pytest.mark.parametrize(
    "account",
    [
        _account(0.07, 0.002),  # opened at 1 long before the first day that all columns share
        _account(0.2, 0.0015),  # opened with 0.2 bitcoin
        _account(0.00005),
    ],
)
def test_an_account_that_starts_near_zero_gets_a_note_and_its_report(account: pd.DataFrame) -> None:
    with pytest.warns(UserWarning) as notes:
        report = report_returns(account, equity=True)
    (note,) = notes
    assert str(note.message) == (
        f"column 'a' starts at {account['a'].iloc[0]:g}, which is fine for the value of an "
        "account; a running return from 0 needs 1 added, or 100 in percent, and interest in "
        "percent takes --percent in place of --equity"
    )
    kept = report.selected.metrics.model_dump()
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the same accounts, opened at 1
        opened = report_returns(account / account.iloc[0], equity=True)
    assert kept == pytest.approx(opened.selected.metrics.model_dump())


@pytest.mark.parametrize("rows", [slice(0, 1), slice(-1, None), slice(-2, None)])
def test_a_setting_that_trades_at_one_end_of_the_file_is_an_account(rows: slice) -> None:
    account = _account().assign(d=1.0)
    account.iloc[rows, 3] = [1.01, 0.99][: len(account.iloc[rows])]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", "'d' varies by")  # it hardly ever trades
        assert report_returns(account, equity=True).strategy.n_trials == 4
        assert report_returns(account[["c", "d"]], equity=True).strategy.n_trials == 2


def test_one_column_of_growth_factors_beside_accounts_is_named() -> None:
    account = _account().assign(d=1 + _returns(4)["d"])
    with pytest.warns(UserWarning, match=f"column 'd' {JUMPS}, with .*; a file holds returns as"):
        report_returns(account, "d", equity=True)


def test_large_moves_are_refused_only_without_an_option() -> None:
    returns = _returns(3, 0.15).clip(lower=-0.95)  # 2x a semiconductor ETF or 3x a coin
    with pytest.raises(ValueError, match=r"average 1\d\.\d%, .*; if they are fractions, mul"):
        report_returns(returns)
    for values, option in ((100 * returns, "percent"), ((1 + returns).cumprod(), "equity")):
        with pytest.warns(UserWarning, match=r"average 1\d\.\d%, .*; check the unit; a file"):
            report = report_returns(values, percent=option == "percent", equity=option == "equity")
        assert report.selected.metrics.annual_volatility == pytest.approx(0.15 * 252**0.5, rel=0.2)


def test_an_account_that_reaches_zero_is_told_what_a_file_holds() -> None:
    with pytest.raises(ValueError, match=r"above 0, got -.*; a file holds returns as fractions"):
        report_returns((1 + _returns(3)).cumprod() - 1, equity=True)


def test_a_column_in_another_unit_is_named_with_its_size() -> None:
    frame = _returns(4)
    size = 100 * frame.std()
    mixed = (frame * 100).assign(d=frame["d"])
    text = f"'d' varies by {size['d'] / 100:.2g}% a day and the column in the middle by "
    with pytest.warns(UserWarning, match=text + r"\S+%; all columns need one unit"):
        report_returns(mixed, "d", percent=True)
    small = frame.mul([1, 1, 1, 0.09])  # as a money fund beside a stock
    with pytest.warns(UserWarning, match="'d' varies by"):
        report_returns(small)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        report_returns(frame.mul([1, 1, 1, 0.2]).assign(c=0.0001), "c")  # cash does not vary


def test_a_yearly_return_no_history_has_is_named() -> None:
    bonds = _returns(3, 0.0002).add(0.0001) * 100  # 2.6% a year, in percent
    with pytest.warns(UserWarning, match=r"'.' returns 1,\d\d\d% a year, .* unit; a file holds"):
        report_returns(bonds)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        report_returns(bonds, percent=True)
        report_returns(_returns(3, 0.037).add(0.0035))  # the best of the coins' years


def test_a_column_of_interest_or_without_trades_is_returns() -> None:
    frame = _returns(4)
    frame["b"] = np.linspace(0.00001, 0.0002, DAYS)
    frame["c"] = 0.0
    frame["d"] = 0.0001
    with pytest.warns(UserWarning, match="'b' varies by"):  # interest moves less than a stock
        assert report_returns(frame, "b").strategy.n_trials == 3


def test_percent_and_equity_are_read_as_said() -> None:
    returns = _returns(3).clip(lower=-0.4)
    plain = report_returns(returns)
    percent = report_returns(returns * 100, percent=True)
    first = pd.DataFrame(1.0, [DATES[0] - pd.Timedelta(days=1)], returns.columns)
    account = 10_000 * (1 + pd.concat([first * 0, returns])).cumprod()
    equity = report_returns(account, equity=True)
    for other in (percent, equity):
        assert other.sample == plain.sample
        assert other.selected.metrics.model_dump() == pytest.approx(
            plain.selected.metrics.model_dump()
        )
    account.iloc[:5, 1] = np.nan  # an account opened later: its first return is a day after
    assert report_returns(account, equity=True).sample.start == DATES[5].date()


def test_an_account_with_one_value_holds_no_returns() -> None:
    account = (1 + _returns(3)).cumprod()
    account.iloc[:-1, 1] = np.nan
    with pytest.raises(ValueError, match="column 'b' holds no returns"):
        report_returns(account, equity=True)


def test_moves_that_may_be_percent_are_named() -> None:
    with pytest.warns(UserWarning, match=r"moves of '.' average \d\.\d%; if .* add --percent"):
        report_returns(_returns(3, 0.0007) * 100)  # a short bond fund in percent
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        report_returns(_returns(3, 0.037))  # bitcoin


# Refusals (point 4)


def _set(row: int, column: str, value: float) -> Callable[[pd.DataFrame], pd.DataFrame]:
    def change(frame: pd.DataFrame) -> pd.DataFrame:
        frame.loc[frame.index[row], column] = value
        return frame

    return change


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            lambda f: f.set_axis([*f.index[:10], f.index[9], *f.index[11:]]),
            "the row of 2010-01-15 follows that of 2010-01-15; expected one row per day",
        ),
        (lambda f: f[::-1], "expected one row per day, oldest first"),
        (lambda f: f.set_axis([*f.index[:9], pd.NaT, *f.index[10:]]), "row 10 has no date"),
        (_set(20, "b", np.nan), "2010-02-01, column 'b': expected a number on every day"),
        (_set(-1, "c", np.nan), "column 'c': expected a number on every day"),
        (_set(20, "b", np.inf), "2010-02-01, column 'b': expected a finite number, got inf"),
        (_set(20, "b", -1.0), "2010-02-01, column 'b': expected a return above -1, .* got -1"),
        (_set(20, "b", -2.5), "2010-02-01, column 'b': .* got -2.5; .* add --percent"),
        (lambda f: f[["a"]], "expected a column for every setting you tried, got 1; .* search"),
        (lambda f: f.set_axis(["a", "b", "a"], axis=1), "2 columns are named 'a'"),
        (lambda f: f.assign(b=np.nan), "column 'b' holds no returns"),
        (
            lambda f: f[:1511],
            "the columns share 1,511 days from 2010-01-04; the checks need at least 1,512",
        ),
        (
            lambda f: f.assign(b=f["b"].where(np.arange(DAYS) >= 100)),
            "the columns share 1,500 days from 2010-05-24, since 'b' starts then",
        ),
        (
            lambda f: f.set_axis(pd.date_range("1990-01-05", periods=DAYS, freq="W-FRI")),
            "rows that are mostly 7 days apart",
        ),
        (lambda f: f.reset_index(drop=True), "expected dates as the index"),
    ],
)
def test_wrong_input_is_refused(
    change: Callable[[pd.DataFrame], pd.DataFrame], message: str
) -> None:
    with pytest.raises(ValueError, match=message) as error:
        report_returns(change(_returns()))
    assert "\n" not in str(error.value)


def test_a_benchmark_the_file_lacks_or_a_lone_setting_beside_it_is_refused() -> None:
    with pytest.raises(ValueError, match="no column is named 'SPY'; the file has 'a', 'b', 'c'"):
        report_returns(_returns(), "SPY")
    with pytest.raises(ValueError, match="got 1; the checks"):
        report_returns(_returns(2), "b")


def test_days_per_year_are_counted_and_compared_with_the_rows() -> None:
    returns = _returns().set_axis(pd.date_range("2015-01-01", periods=DAYS))
    with pytest.warns(
        UserWarning, match=r"about 365 rows a year \(.*\) and yearly figures count 252"
    ):
        fewer = report_returns(returns)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        report = report_returns(returns, days_per_year=365)
        report_returns(_returns())  # weekdays, about 261 a year
    with pytest.raises(ValueError, match="at least one day per year, got 0"):
        report_returns(returns, days_per_year=0)
    assert report.sample.years == DAYS / 365
    assert f"over the remaining {0.3 * DAYS / 365:.1f} years" in report.checks.holdout.summary
    assert report.selected.metrics.sharpe == pytest.approx(
        np.sqrt(365 / 252) * np.float64(fewer.selected.metrics.sharpe)
    )


def test_days_left_out_are_noted_whatever_the_days_per_year() -> None:
    long = _returns().set_axis(pd.bdate_range("2010-01-04", periods=DAYS))
    more = pd.concat([long, long.set_axis(pd.bdate_range("2016-02-22", periods=DAYS))])
    flat = np.random.default_rng(0).random(len(more) // 20).repeat(20)  # runs of 20 days
    for kept, rows in ((flat > 0.12, 252), (flat > 0.44, 252), (flat > 0.44, 150)):
        with pytest.warns(UserWarning, match="a day without a position needs a row of 0, and --d"):
            report_returns(more[kept], days_per_year=rows)
    year = (more.index < "2015-01-01") | (more.index > "2015-12-31")
    with pytest.warns(UserWarning, match=r"\(\d in the year after 201\d-\d\d-\d\d\)"):
        report_returns(more[year])
    holidays = np.arange(len(more)) % 11 != 0  # 9% of weekdays, as in Shanghai's worst year
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        report_returns(more[holidays])


# The file


def _read(tmp_path: Path, text: str) -> pd.DataFrame:
    path = tmp_path / "returns.csv"
    path.write_text(text, encoding="utf-8")
    return read_returns(path)


@pytest.mark.parametrize("name", ["date", "Date", "", "datetime"])
@pytest.mark.parametrize(
    "stamp", ["{}", "{} 00:00:00", "{}T05:00:00", "{} 05:00:00+00:00", "{} 00:00:00-05:00"]
)
def test_the_first_column_is_the_date(tmp_path: Path, name: str, stamp: str) -> None:
    days = ["2024-01-02", "2024-01-03"]
    rows = "".join(f"{stamp.format(day)},0.01,\n" for day in days)
    frame = _read(tmp_path, f'{name},"fast=1,slow=2",b\n{rows}\n')
    assert list(frame.index) == [pd.Timestamp(day) for day in days]
    assert list(frame.columns) == ["fast=1,slow=2", "b"]
    assert frame["b"].isna().all()


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "row 1: expected a header, got an empty file"),
        ("date,a\n03/04/2024,1\n", "row 2, column 1: expected a date as YYYY-MM-DD, got '03/04"),
        ("date,a\n2024-01-02,1\nTotal,1\n", "row 3, column 1: expected a date as YYYY-MM-DD"),
        ("date,a,b\n2024-01-02,1,1.2%\n", "row 2, column 'b': expected a number, got '1.2%'"),
        ("date,a,b\n2024-01-02,1\n", "row 2: expected 3 fields as in the header, got 2"),
        ("date,x=1,y=2\n2024-01-02,1\n", 'a name with a comma, such as "fast=10,slow=200", needs'),
        (
            "date;a;b\n2024-01-02;0,1;0,2\n",
            "row 1: expected commas between the fields, got 'date;a",
        ),
        ("date\ta=1,b=2\n2024-01-02\t0.1\n", "row 1: expected commas between the fields, got 'da"),
    ],
)
def test_a_field_that_cannot_be_read_is_named(tmp_path: Path, text: str, message: str) -> None:
    with pytest.raises(ValueError) as error:
        _read(tmp_path, text)
    assert message in str(error.value)
