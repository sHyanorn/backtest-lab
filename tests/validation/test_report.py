import json
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from backtest_lab.engine.backtest import Costs, Prices
from backtest_lab.engine.metrics import ANNUALIZATION, max_drawdown, summarize
from backtest_lab.strategies import MarketData
from backtest_lab.validation import report as report_module
from backtest_lab.validation.ledger import OtherSweeps
from backtest_lab.validation.pbo import cscv
from backtest_lab.validation.purged_kfold import purged_cv
from backtest_lab.validation.report import (
    EFFICIENCY_LINES,
    PBO_LINES,
    PROBABILITY_LINES,
    SENSITIVITY_LINES,
    SHARPE_LINES,
    Settings,
    build_report,
    buy_and_hold,
    enough_trials,
    logit_histogram,
    min_backtest_verdict,
    overall_summary,
    pbo_verdict,
    probability_verdict,
    retention_verdict,
    sensitivity_verdict,
    stated,
    worst,
)
from backtest_lab.validation.report_schema import CheckVerdict, Report, Verdict, json_schema
from backtest_lab.validation.search import Grid, Trials, run_grid
from backtest_lab.validation.selection import best_trial, ranking_daily_sharpe
from backtest_lab.validation.sensitivity import sensitivity
from backtest_lab.validation.sharpe_stats import (
    average_correlation,
    deflated_sharpe_ratio,
    dsr_inputs,
    effective_trials,
    mean_squared_correlation,
    min_backtest_length,
    min_track_record_length,
    probabilistic_sharpe_ratio,
    sharpe_moments,
)
from backtest_lab.validation.walk_forward import holdout, walk_forward
from tests.factories import synthetic_market

SCHEMA = Path(__file__).parents[2] / "docs" / "report.schema.json"
DEMO = Path(__file__).parents[2] / "results" / "demo"
SETTINGS = Settings(is_days=500, oos_days=250)


@cache
def _ma_case() -> tuple[Trials, MarketData, Report]:
    data = synthetic_market(n=2600, seed=3, drift=0.0003)
    grid = Grid.of(
        {"fast": [5, 10, 20], "slow": [40, 60, 100], "allow_short": [False, True]},
        {"ticker": "SPY"},
    )
    trials = run_grid("ma_crossover", grid, data, processes=1)
    return trials, data, build_report(trials, data, "SPY", SETTINGS)


def test_retention_verdict() -> None:
    assert retention_verdict(0.1, 0.5) == "green"
    assert retention_verdict(0.1, 0.4999) == "yellow"
    assert retention_verdict(0.1, 0.0001) == "yellow"
    assert retention_verdict(0.0, 0.9) == "red"
    assert retention_verdict(-0.1, 0.9) == "red"
    assert retention_verdict(0.1, None) == "red"
    assert retention_verdict(float("nan"), 0.9) == "red"


def test_pbo_verdict() -> None:
    assert pbo_verdict(0.0) == pbo_verdict(0.10) == "green"
    assert pbo_verdict(0.1001) == pbo_verdict(0.30) == "yellow"
    assert pbo_verdict(0.3001) == pbo_verdict(1.0) == "red"


def test_probability_verdict() -> None:
    assert probability_verdict(0.95) == "green"
    assert probability_verdict(0.9499) == probability_verdict(0.5) == "yellow"
    assert probability_verdict(0.4999) == probability_verdict(None) == "red"


def test_min_backtest_verdict() -> None:
    assert min_backtest_verdict(5.0, 5.0) == "green"
    assert min_backtest_verdict(5.0, 4.99) == "red"
    assert min_backtest_verdict(None, 30.0) == "red"


def test_sensitivity_verdict() -> None:
    assert sensitivity_verdict(1.0, 0.75, True) == "green"
    assert sensitivity_verdict(1.0, 0.7499, True) == sensitivity_verdict(1.0, 0.5, True) == "yellow"
    assert sensitivity_verdict(1.0, 0.4999, True) == "red"
    assert sensitivity_verdict(0.0, 1.0, True) == sensitivity_verdict(1.0, None, True) == "red"
    assert sensitivity_verdict(1.0, None, False) == "yellow"


@pytest.mark.parametrize("n", [5, 18, 34, 100, 128])
def test_logit_histogram_counts_every_combination(n: int) -> None:
    # The winner ranks first or last OOS in many splits; those logits are +-ln N.
    x = 0.01 * np.random.default_rng(0).standard_normal((1000, n)) + np.linspace(0, 0.002, n)
    result = cscv(x, blocks=16)
    counts, edges = logit_histogram(result.logits, n)
    assert counts.sum() == len(result.logits) == 12_870
    assert edges[0] == -edges[-1] == pytest.approx(-math.log(n))


def test_bins_left_of_zero_hold_the_logits_pbo_counts() -> None:
    # Every averaged rank from 1 to N, as in selection_logits; rank (N + 1) / 2 gives a
    # logit of exactly 0, which PBO counts as overfit.
    for n in range(2, 201):
        omega = np.arange(2, 2 * n + 1) / 2 / (n + 1)
        logits = np.log(omega / (1 - omega))
        counts, edges = logit_histogram(logits, n)
        half = len(counts) // 2
        assert edges[half] == 0.0, n
        assert counts[:half].sum() == (logits <= 0).sum(), n
        assert counts.sum() == len(logits), n


@pytest.mark.parametrize("name", ["ma_crossover", "momentum", "random_signal"])
def test_registered_histograms_are_unchanged(name: str) -> None:
    # With the same edges, the counts differ from the earlier rule (bins closed on the
    # left, so a logit of 0 fell right of the centre) only for logits equal to 0. The bins
    # left of the centre of each registered histogram already hold every logit PBO counts,
    # so none was 0 and the counts are the same.
    report = json.loads((DEMO / f"{name}.json").read_text(encoding="utf-8"))
    pbo = report["checks"]["pbo"]
    histogram = pbo["details"]["logits"]
    _, edges = logit_histogram(np.zeros(0), report["strategy"]["n_trials"])
    assert histogram["edges"] == [float(e) for e in edges]
    overfit = round(pbo["metrics"]["pbo"] * pbo["metrics"]["n_combinations"])
    assert sum(histogram["counts"][: len(edges) // 2]) == overfit


def test_worst() -> None:
    assert worst(["green", "yellow", "green"]) == "yellow"
    assert worst(["green", "red", "yellow"]) == "red"
    assert worst(["green"]) == "green"
    assert worst(["green", "not_assessable"]) == "yellow"  # never green (D041)
    assert worst(["not_assessable", "red"]) == "red"


def test_committed_schema_matches_the_models() -> None:
    assert SCHEMA.read_text(encoding="utf-8") == json_schema(), (
        "regenerate with: python -m backtest_lab.validation.report_schema > docs/report.schema.json"
    )


def test_report_is_deterministic_and_round_trips() -> None:
    trials, data, report = _ma_case()
    again = build_report(trials, data, "SPY", SETTINGS)
    text = report.model_dump_json(indent=2)
    assert again.model_dump_json(indent=2) == text
    assert Report.model_validate_json(text) == report
    assert "NaN" not in text and "Infinity" not in text


def test_days_per_year_change_no_verdict() -> None:
    trials, data, report = _ma_case()
    daily = build_report(trials, data, "SPY", replace(SETTINGS, days_per_year=365))
    ours, theirs = report.checks.model_dump(), daily.checks.model_dump()
    assert {k: c["verdict"] for k, c in ours.items()} == {
        k: c["verdict"] for k, c in theirs.items()
    }

    root = math.sqrt(365 / 252)
    scales = {  # every yearly figure, and what 365 days a year make of it
        "holdout": {"is_sharpe": root, "oos_sharpe": root},
        "walk_forward": {"is_return": root**2, "oos_return": root**2, "oos_sharpe": root},
        "purged_cv": {"cv_sharpe": root, "train_sharpe": root},
        "pbo": {},
        "deflated_sharpe": {"sharpe": root, "expected_max_sharpe": root},
        "track_record": {"sharpe": root, "min_track_record_years": root**-2, "years": root**-2},
        "min_backtest_length": {
            "min_backtest_years": root**-2,
            "upper_bound_years": root**-2,
            "years": root**-2,
            "target_sharpe": root,
        },
        "sensitivity": {"best_sharpe": root, "neighbour_mean": root, "neighbour_std": root},
    }
    for check, scale in scales.items():
        expected = {
            k: v * scale.get(k, 1.0) if isinstance(v, float) else v
            for k, v in ours[check]["metrics"].items()
        }
        assert theirs[check]["metrics"] == pytest.approx(expected), check
    window = theirs["walk_forward"]["details"]["windows"][0]
    assert window["is_sharpe"] == pytest.approx(
        root * ours["walk_forward"]["details"]["windows"][0]["is_sharpe"]
    )
    x = trials.returns.to_numpy()[:, report.selected.trial]
    assert daily.selected.metrics.model_dump() == pytest.approx(summarize(x, 365))
    assert daily.sample.years == len(x) / 365


def test_report_contents() -> None:
    trials, data, report = _ma_case()
    x = trials.returns.to_numpy()
    best = best_trial(x)
    assert report.selected.trial == best
    assert report.selected.params == trials.params[best]
    assert report.strategy.n_trials == 18
    assert report.sample.n_days == len(x)
    assert report.selected.metrics.sharpe == pytest.approx(summarize(x[:, best])["sharpe"])

    bench = buy_and_hold("SPY", data, trials.costs).loc[trials.returns.index].to_numpy()
    assert report.benchmark is not None
    assert report.benchmark.metrics.cagr == pytest.approx(summarize(bench)["cagr"])
    assert report.benchmark.difference.sharpe == pytest.approx(
        summarize(x[:, best])["sharpe"] - summarize(bench)["sharpe"]
    )

    checks = report.checks.model_dump()
    assert report.overall.verdict == worst([c["verdict"] for c in checks.values()])
    assert all(c["summary"].endswith(".") for c in checks.values())

    assert sum(report.checks.pbo.details.logits.counts) == report.checks.pbo.metrics.n_combinations

    assert report.checks.sensitivity is not None
    heat = report.checks.sensitivity.details.heatmap
    assert heat is not None and (heat.x.name, heat.y and heat.y.name) == ("fast", "slow")
    assert heat.trials[heat.best.y][heat.best.x] == best

    # The two estimates of the independent trials straddle the floor of 10 and the smaller
    # one decides, so a pass is withheld.
    dsr = report.checks.deflated_sharpe
    by_corr = dsr.metrics.n_effective_correlation
    by_eig = dsr.metrics.n_effective_eigenvalue
    assert by_corr is not None and by_eig is not None
    assert min(by_corr, by_eig) < 10 <= max(by_corr, by_eig)
    assert (report.checks.pbo.verdict, dsr.verdict) == ("not_assessable", "not_assessable")


@dataclass(frozen=True)
class MovingAverage:
    """The registered moving-average crossover, written outside the registry."""

    ticker: str = "SPY"
    fast: int = 50
    slow: int = 200
    allow_short: bool = False

    @property
    def warmup(self) -> int:
        return self.slow - 1

    def weights(self, data: MarketData) -> pd.DataFrame:
        close = data.prices.close[self.ticker]
        fast = close.rolling(self.fast).mean()
        slow = close.rolling(self.slow).mean()
        w = pd.Series(np.where(fast > slow, 1.0, -1.0 if self.allow_short else 0.0), close.index)
        return w.where(slow.notna()).to_frame(self.ticker)


def test_a_strategy_outside_the_registry_gives_the_registered_report() -> None:
    trials, data, registered = _ma_case()
    # Two processes, so the workers receive the class itself.
    own = run_grid(MovingAverage, trials.grid, data, processes=2)
    pd.testing.assert_frame_equal(own.returns, trials.returns, check_exact=True)
    got = build_report(own, data, "SPY", SETTINGS).model_dump(mode="json")
    want = registered.model_dump(mode="json")
    assert (got["strategy"].pop("name"), want["strategy"].pop("name")) == (
        "MovingAverage",
        "ma_crossover",
    )
    assert got == want


def test_a_constant_rate_series_gives_the_report_of_the_rate() -> None:
    trials, data, plain = _ma_case()
    rate = 2e-4
    series = pd.Series(rate, index=data.prices.close.index, name="FLAT")

    def report(prices: Prices) -> Report:
        market = MarketData(prices)
        searched = run_grid("ma_crossover", trials.grid, market, processes=1)
        return build_report(searched, market, "SPY", SETTINGS)

    number = report(replace(data.prices, cash_rate=rate))
    named = report(replace(data.prices, cash_rate=series))
    assert (plain.cash_rate, number.cash_rate, named.cash_rate) == (0.0, rate, "FLAT")
    assert number.selected.metrics != plain.selected.metrics
    # Apart from the recorded rate, the number or the series' name, every byte is the same.
    same = named.model_copy(update={"cash_rate": rate})
    assert same.model_dump_json(indent=2) == number.model_dump_json(indent=2)


def test_a_report_refuses_data_with_another_cash_rate() -> None:
    trials, data, _ = _ma_case()
    with pytest.raises(ValueError, match="cash rate"):
        build_report(trials, data.with_cash_rate(2e-4), "SPY", SETTINGS)


def test_reports_record_the_borrow_rate_and_older_ones_read_as_zero() -> None:
    _, _, report = _ma_case()
    assert report.schema_version == "1.3"
    assert report.costs is not None and report.costs.borrow_bps == 25.0
    old = report.model_dump(mode="json") | {"schema_version": "1.2"}
    del old["costs"]["borrow_bps"]
    costs = Report.model_validate(old).costs
    assert costs is not None and costs.borrow_bps == 0.0
    for path in DEMO.glob("*.json"):
        costs = Report.model_validate_json(path.read_text(encoding="utf-8")).costs
        assert costs is not None and costs.borrow_bps == 0


def test_reports_written_before_the_cash_rate_read_as_zero() -> None:
    _, _, report = _ma_case()
    old = report.model_dump(mode="json") | {"schema_version": "1.1"}
    del old["cash_rate"]
    assert Report.model_validate(old).cash_rate == 0.0
    for path in DEMO.glob("*.json"):
        assert Report.model_validate_json(path.read_text(encoding="utf-8")).cash_rate == 0.0


def test_buy_and_hold_earns_the_cash_rate_until_it_lists() -> None:
    prices = synthetic_market(n=300, tickers=("SPY", "IEF"), seed=4).prices
    listed = np.arange(300)[:, None] >= [0, 100]  # IEF lists on row 100
    rates = pd.Series(np.linspace(1e-4, 3e-4, 300), index=prices.close.index, name="R")
    market = MarketData(
        Prices(prices.open.where(listed), prices.close.where(listed), cash_rate=rates)
    )
    held = buy_and_hold("IEF", market, Costs())
    # Flat through the open of row 101, so each night up to then pays the cash rate.
    np.testing.assert_allclose(held.iloc[:100], rates.iloc[:100], rtol=1e-12)


def test_statistics_receive_the_documented_inputs() -> None:
    # METHODS Sections 5-7: the selected trial's daily Sharpe ratio, skewness and raw
    # kurtosis over all T rows, the variance of all N daily Sharpe ratios, N-hat in DSR and
    # MinBTL, and an annualized MinBTL target compared with T / 252 years.
    trials, _, report = _ma_case()
    x = trials.returns.to_numpy()
    n_days, n_trials = x.shape
    sr = ranking_daily_sharpe(x)
    m = sharpe_moments(x[:, best_trial(x)])
    variance = float(np.var(sr, ddof=1))
    by_correlation = effective_trials(average_correlation(x), n_trials)
    by_eigenvalue = effective_trials(mean_squared_correlation(x), n_trials)
    n_eff = max(by_correlation, by_eigenvalue)
    assert by_correlation != by_eigenvalue
    target = float(np.sqrt(ANNUALIZATION) * m.daily_sharpe)

    dsr = report.checks.deflated_sharpe.metrics
    assert dsr.n_effective_correlation == by_correlation
    assert dsr.n_effective_eigenvalue == by_eigenvalue
    assert (dsr.n_trials, dsr.n_effective, dsr.sharpe_variance) == (n_trials, n_eff, variance)
    assert (dsr.skewness, dsr.kurtosis) == (m.skewness, m.kurtosis)
    assert dsr.dsr == deflated_sharpe_ratio(
        m.daily_sharpe, variance, n_eff, n_days, m.skewness, m.kurtosis
    )
    assert dsr.dsr is not None and 0.05 < dsr.dsr < 0.95  # not saturated, so N vs N-hat shows

    track = report.checks.track_record.metrics
    assert track.psr == probabilistic_sharpe_ratio(
        m.daily_sharpe, 0.0, n_days, m.skewness, m.kurtosis
    )
    trl = min_track_record_length(m.daily_sharpe, 0.0, m.skewness, m.kurtosis, 0.05)
    assert track.min_track_record_years == trl / ANNUALIZATION

    btl = report.checks.min_backtest_length.metrics
    assert btl.years == n_days / ANNUALIZATION
    assert btl.n_effective == n_eff
    assert btl.target_sharpe == target
    assert btl.min_backtest_years == min_backtest_length(n_eff, target)

    assert report.checks.sensitivity is not None
    assert report.checks.sensitivity.metrics.best_sharpe == np.sqrt(ANNUALIZATION) * sr.max()


def test_weekly_series() -> None:
    trials, _, report = _ma_case()
    series = report.series
    best = trials.returns[report.selected.trial].to_numpy()
    assert series.benchmark is not None
    assert len(series.dates) == len(series.selected.equity) == len(series.benchmark.drawdown)
    assert all(a < b for a, b in zip(series.dates, series.dates[1:], strict=False))
    assert series.dates[-1] == trials.returns.index[-1].date()
    assert series.selected.equity[-1] == pytest.approx(np.prod(1 + best), abs=1e-6)
    # the weekly minimum keeps the deepest daily drawdown
    assert min(series.selected.drawdown) == pytest.approx(max_drawdown(best), abs=1e-6)
    weeks = pd.DatetimeIndex(trials.returns.index).to_period("W").nunique()
    assert len(series.dates) == weeks


def test_random_signals_do_not_pass() -> None:
    data = synthetic_market(n=1500, seed=1000)
    grid = Grid.of({"seed": list(range(50))}, {"ticker": "SPY", "hold": 5})
    trials = run_grid("random_signal", grid, data, processes=1)
    report = build_report(trials, data, "SPY", Settings(is_days=250, oos_days=125))
    assert report.checks.deflated_sharpe.verdict in ("yellow", "red")
    assert report.checks.pbo.verdict != "not_assessable"  # 50 unrelated trials can be judged
    assert report.overall.verdict != "green"


def test_too_few_independent_trials_get_no_pbo_or_dsr_verdict() -> None:
    data = synthetic_market(n=2600, seed=3, drift=0.0003)
    grid = Grid.of({"fast": [5, 10], "slow": [60, 100]}, {"ticker": "SPY"})
    trials = run_grid("ma_crossover", grid, data, processes=1)
    report = build_report(trials, data, "SPY", SETTINGS)
    checks = report.checks
    dsr = checks.deflated_sharpe.metrics
    assert dsr.n_effective_correlation is not None and dsr.n_effective_eigenvalue is not None
    fewest = min(dsr.n_effective_correlation, dsr.n_effective_eigenvalue)
    for check in (checks.pbo, checks.deflated_sharpe):
        assert check.verdict == "not_assessable"
        assert check.summary == (
            f"Only about {fewest:.1f} of the 4 settings tried are independent; "
            "this check needs at least 10. The 4 settings are this sweep's alone, since no "
            "ledger of other sweeps was given."
        )
    assert dsr.dsr is not None  # the figures stay in the report
    others = [c.verdict for key, c in checks if key not in ("pbo", "deflated_sharpe")]
    assert "not_assessable" not in others
    assert set(others) == {"green", "yellow"}
    assert report.overall.verdict == "yellow"
    assert report.overall.summary.startswith(
        "No check fails, but 2 of 8 are borderline (Walk-forward analysis, Parameter "
        "sensitivity) and 2 cannot be assessed (Probability of backtest overfitting, "
        "Deflated Sharpe ratio):"
    )


def test_trials_that_never_trade_do_not_count_towards_the_floor() -> None:
    data = synthetic_market(n=2600, seed=3, drift=0.0003)
    grid = Grid.of(
        {"entry_z": [1.0, *(float(z) for z in range(5, 15))]},
        {"ticker": "SPY", "lookback": 20, "allow_short": False},
    )
    trials = run_grid("mean_reversion", grid, data, processes=1)
    x = trials.returns.to_numpy()
    assert (x.std(axis=0) > 0).sum() == 1 and x.shape[1] == 11
    dsr = build_report(trials, data, "SPY", SETTINGS).checks.deflated_sharpe
    assert dsr.metrics.dsr is not None and dsr.metrics.dsr >= 0.5  # yellow if it were judged
    assert dsr.verdict == "not_assessable"
    assert dsr.summary.startswith("Only about 1.0 of the 11 settings tried")


def test_a_fail_still_counts_with_too_few_independent_trials() -> None:
    data = synthetic_market(n=2600, seed=1, drift=0.0005)
    grid = Grid.of({"fast": [5, 10, 20], "slow": [40, 60, 100]}, {"ticker": "SPY"})
    report = build_report(run_grid("ma_crossover", grid, data, processes=1), data, "SPY", SETTINGS)
    checks = report.checks
    assert checks.pbo.metrics.pbo > 0.30
    assert checks.pbo.verdict == "red"
    assert checks.pbo.summary.startswith("In 41% of 12,870 ways")
    dsr = checks.deflated_sharpe
    assert dsr.metrics.dsr is not None and dsr.metrics.dsr >= 0.95  # a pass is withheld
    assert dsr.verdict == "not_assessable"
    assert "red" not in [c.verdict for key, c in checks if key != "pbo"]
    assert report.overall.verdict == "red"
    assert report.overall.summary.startswith(
        "1 of 8 checks fails (Probability of backtest overfitting):"
    )


def test_the_reported_count_is_not_rounded_up_to_the_floor() -> None:
    data = synthetic_market(n=8000, seed=2)  # a PBO under 0.10, which the floor withholds
    grid = Grid.of({"seed": list(range(10))}, {"ticker": "SPY", "hold": 5})
    trials = run_grid("random_signal", grid, data, processes=1)
    report = build_report(trials, data, "SPY", SETTINGS)
    assert report.checks.deflated_sharpe.metrics.n_effective > 9.95
    summary = report.checks.pbo.summary
    assert summary == (
        "Only about 9.9 of the 10 settings tried are independent; this check needs at least 10. "
        "The 10 settings are this sweep's alone, since no ledger of other sweeps was given."
    )


def test_ten_independent_trials_are_enough() -> None:
    assert not enough_trials(9.99)
    assert enough_trials(10.0)


@pytest.mark.parametrize(
    ("verdicts", "summary"),
    [
        (
            {"pbo": "not_assessable", "deflated_sharpe": "not_assessable"},
            "No check fails, but 2 of 8 cannot be assessed (Probability of backtest "
            "overfitting, Deflated Sharpe ratio): treat the selected setting's performance "
            "with caution.",
        ),
        (
            {"holdout": "yellow", "pbo": "not_assessable"},
            "No check fails, but 1 of 8 is borderline (Holdout split) and 1 cannot be "
            "assessed (Probability of backtest overfitting): treat the selected setting's "
            "performance with caution.",
        ),
    ],
)
def test_overall_summary_names_the_checks_that_cannot_be_assessed(
    verdicts: dict[str, CheckVerdict], summary: str
) -> None:
    _, _, report = _ma_case()
    changed = {
        key: check.model_copy(update={"verdict": verdicts.get(key, "green")})
        for key, check in report.checks
    }
    overall = overall_summary(report.checks.model_copy(update=changed))
    assert overall == ("yellow", summary)


TELL_MORE = (
    " The settings may be equally good or equally lucky, and the p-values against buy and "
    "hold tell more (docs/GUIDE.md, The p-values)."
)


@pytest.mark.parametrize(
    ("verdict", "pbo", "summary"),
    [
        (
            "red",
            0.4167,
            "1 of 8 checks fails (Probability of backtest overfitting): in 42% of the ways to "
            "split the history into two halves, the best setting of one half ranked in the lower "
            "half of the settings on the other." + TELL_MORE,
        ),
        (
            "yellow",
            0.1004,
            "No check fails, but 1 of 8 is borderline (Probability of backtest overfitting): in "
            "just over 10% of the ways to split the history into two halves, the best setting of "
            "one half ranked in the lower half of the settings on the other." + TELL_MORE,
        ),
    ],
)
def test_pbo_alone_says_what_it_measures(verdict: Verdict, pbo: float, summary: str) -> None:
    # PBO is high as well when all settings are about equally good (METHODS Section 4).
    _, _, report = _ma_case()
    changed = {
        key: check.model_copy(update={"verdict": verdict if key == "pbo" else "green"})
        for key, check in report.checks
    }
    metrics = report.checks.pbo.metrics.model_copy(update={"pbo": pbo})
    changed["pbo"] = changed["pbo"].model_copy(update={"metrics": metrics})
    checks = report.checks.model_copy(update=changed)
    assert overall_summary(checks) == (verdict, summary)
    holdout = checks.holdout.model_copy(update={"verdict": verdict})
    both = overall_summary(checks.model_copy(update={"holdout": holdout}))
    assert both[0] == verdict and TELL_MORE not in both[1]


def _dsr_summary(x: npt.NDArray[np.float64]) -> str:
    """The DSR summary of a report on the trials `x`."""
    m, variance = dsr_inputs(x)
    rho, squared = average_correlation(x), mean_squared_correlation(x)
    n = x.shape[1]
    estimates = effective_trials(rho, n), effective_trials(squared, n)
    counts = report_module._TrialCounts(n, *estimates, fewest=min(estimates))
    return report_module._dsr_check(m, variance, counts, rho, len(x), "", SETTINGS).summary


def test_the_dsr_summary_calls_the_bar_luck_only_while_the_spread_is_that_of_luck() -> None:
    # METHODS Section 5: settings of the same true Sharpe ratio, half of it shared risk, then
    # the same with a second grid that loses.
    for seed in range(20):
        rng = np.random.default_rng(seed)
        common = rng.standard_normal((2520, 1))
        x = 0.01 * (common + rng.standard_normal((2520, 40))) / math.sqrt(2) + 0.0005
        assert "expected from the luckiest of them by chance is" in _dsr_summary(x)
        x[:, 20:] -= 0.0015
        summary = _dsr_summary(x)
        assert "by chance" not in summary
        found = re.search(
            r"true Sharpe ratio beats the bar of (\d\.\d\d) is .+%\. The settings differ by more "
            r"than luck usually explains, which raises the bar: luck alone would put it at "
            r"(\d\.\d\d)\.$",
            summary,
        )
        assert found is not None and float(found[1]) >= 2 * float(found[2])


def test_sensitivity_without_neighbours_cannot_be_assessed() -> None:
    data = synthetic_market(n=1600, seed=4)
    grid = Grid.of({"fast": [10], "slow": [40], "allow_short": [False, True]}, {"ticker": "SPY"})
    trials = run_grid("ma_crossover", grid, data, processes=1)
    check = build_report(trials, data, "SPY", SETTINGS).checks.sensitivity
    assert check is not None
    assert check.verdict == "yellow"
    assert check.metrics.n_neighbours == 0 and check.metrics.retention is None
    assert check.details.heatmap is None
    assert check.summary.startswith("No ordered parameter takes more than one value")


@dataclass(frozen=True)
class Above:
    """Long above the moving average, with weights of True and False or of 1 and 0."""

    days: int
    flags: bool

    @property
    def warmup(self) -> int:
        return self.days - 1

    def weights(self, data: MarketData) -> pd.DataFrame:
        close = data.prices.close[["SPY"]]
        above = close > close.rolling(self.days).mean()
        return above if self.flags else above.astype(float)


def test_weights_of_true_and_false_are_1_and_0() -> None:
    data = synthetic_market(n=1600, seed=4)
    flags, numbers = (
        build_report(
            run_grid(Above, Grid.of({"days": [20, 40, 60]}, {"flags": f}), data, processes=1),
            data,
            "SPY",
        )
        for f in (True, False)
    )
    assert flags.checks.walk_forward.metrics == numbers.checks.walk_forward.metrics
    assert flags.selected.metrics == numbers.selected.metrics


def test_report_states_the_minimum_sample() -> None:
    data = synthetic_market(n=1400)
    trials = run_grid("ma_crossover", Grid.of({"fast": [5, 10], "slow": [40]}), data, processes=1)
    assert Settings().min_days == 1260 + 252
    with pytest.raises(ValueError, match="share 1360 days; these settings need at least 1512"):
        build_report(trials, data, "SPY")


def test_earlier_trials_join_pbo_the_sharpe_variance_and_n_hat() -> None:
    # METHODS Section 5: on the dates all trials share (D048)
    trials, data, alone = _ma_case()
    grid = Grid.of({"seed": list(range(6))}, {"ticker": "SPY", "hold": 5})
    earlier = run_grid("random_signal", grid, data, processes=1).returns.iloc[300:]
    report = build_report(trials, data, "SPY", SETTINGS, OtherSweeps((("a", earlier),)))
    x = pd.concat([trials.returns, earlier], axis=1, join="inner").to_numpy()
    n = x.shape[1]
    dsr, pbo = report.checks.deflated_sharpe.metrics, report.checks.pbo
    assert (dsr.n_trials, len(x)) == (18 + 6, len(earlier))
    assert dsr.sharpe_variance == float(np.var(ranking_daily_sharpe(x), ddof=1))
    assert dsr.n_effective_correlation == effective_trials(average_correlation(x), n)
    assert dsr.n_effective_eigenvalue == effective_trials(mean_squared_correlation(x), n)
    assert pbo.metrics.pbo == cscv(x, SETTINGS.blocks).pbo
    own = alone.checks
    assert dsr.sharpe_variance != own.deflated_sharpe.metrics.sharpe_variance
    assert dsr.n_effective_correlation != own.deflated_sharpe.metrics.n_effective_correlation
    assert pbo.metrics.pbo != own.pbo.metrics.pbo
    assert (
        "The 24 settings are this sweep's 18 and 6 from 1 other sweep on the same data (sweep a: 6)"
        in (pbo.summary)
    )


def test_without_a_ledger_the_summaries_say_only_this_sweep_counts() -> None:
    # A grid run without a ledger cannot count the other grids run on the same data (D055).
    checks = _ma_case()[2].checks
    alone = " The 18 settings are this sweep's alone, since no ledger of other sweeps was given."
    assert checks.deflated_sharpe.summary.endswith(alone)
    assert checks.pbo.summary.endswith(alone)


def test_earlier_trials_must_share_enough_days() -> None:
    trials, data, _ = _ma_case()
    earlier = trials.returns.iloc[-700:]
    with pytest.raises(ValueError, match="share 700 days with those of other sweeps"):
        build_report(trials, data, "SPY", SETTINGS, OtherSweeps((("a", earlier),)))


def test_benchmark_takes_no_part_in_the_verdicts() -> None:
    data = synthetic_market(n=2000, tickers=("SPY", "IEF"), seed=5, drift=(0.0003, 0.0))
    grid = Grid.of({"fast": [5, 10], "slow": [40, 60]}, {"ticker": "SPY"})
    trials = run_grid("ma_crossover", grid, data, processes=1)
    spy = build_report(trials, data, "SPY", SETTINGS)
    ief = build_report(trials, data, "IEF", SETTINGS)
    assert spy.benchmark is not None and ief.benchmark is not None
    assert spy.benchmark.metrics != ief.benchmark.metrics
    assert spy.checks == ief.checks
    assert spy.overall.verdict == ief.overall.verdict
    assert spy.overall.summary == ief.overall.summary


def test_report_needs_two_trials() -> None:
    data = synthetic_market(n=300)
    trials = run_grid("ma_crossover", Grid.of({"fast": [5], "slow": [20]}), data, processes=1)
    with pytest.raises(ValueError, match="two trials"):
        build_report(trials, data, "SPY")


def test_json_keeps_check_order_for_the_dashboard() -> None:
    _, _, report = _ma_case()
    keys = list(json.loads(report.model_dump_json())["checks"])
    assert keys == [
        "holdout",
        "walk_forward",
        "purged_cv",
        "pbo",
        "deflated_sharpe",
        "track_record",
        "min_backtest_length",
        "sensitivity",
    ]


def _side(x: float, line: float) -> int:
    return (x > line) - (x < line)


@pytest.mark.parametrize(
    ("lines", "spec"),
    [
        (PBO_LINES, ".0%"),
        (PROBABILITY_LINES, ".0%"),
        (EFFICIENCY_LINES, ".0%"),
        (SENSITIVITY_LINES, ".0%"),
        (SHARPE_LINES, ".2f"),
        ((8.04,), ".1f"),
    ],
)
def test_a_stated_value_keeps_its_side_of_every_line(lines: tuple[float, ...], spec: str) -> None:
    scale = 100 if spec.endswith("%") else 1
    step = 1 / scale / 10 ** int(spec[1:-1])  # one unit of the last digit shown
    for line in lines:
        for offset in (-0.4, -0.04, -4e-4, 0.0, 4e-4, 0.04, 0.4):
            x = line + offset * step
            text = stated(x, lines, spec)
            if text.startswith("just "):
                word, value = text.split()[1:]
                assert value == format(line, spec) and word == ("under" if x < line else "over")
                continue
            shown = float(text.removesuffix("%")) / scale
            assert [_side(shown, c) for c in lines] == [_side(x, c) for c in lines], text


@pytest.mark.parametrize(
    ("x", "lines", "text"),
    [
        (0.9451495, PROBABILITY_LINES, "94.5%"),  # the registered moving-average DSR
        (0.9999965, PROBABILITY_LINES, "just under 100%"),  # its PSR
        (0.996, PROBABILITY_LINES, "99.6%"),
        (0.95, PROBABILITY_LINES, "95%"),
        (0.62, PROBABILITY_LINES, "62%"),
        (3_853 / 12_870, PBO_LINES, "29.9%"),  # the registered random-signal PBO
        (0.104, PBO_LINES, "10.4%"),
        (-0.004, EFFICIENCY_LINES, "-0.4%"),
        (None, PROBABILITY_LINES, "undefined"),
    ],
)
def test_stated_examples(x: float | None, lines: tuple[float, ...], text: str) -> None:
    assert stated(x, lines) == text


@pytest.mark.parametrize(
    ("x", "text"),
    [(0.79, "0.79"), (0.004, "0.004"), (-0.004, "-0.004"), (4e-4, "just over 0.00"), (0.0, "0.00")],
)
def test_sharpe_ratios_near_zero_keep_their_sign(x: float, text: str) -> None:
    assert stated(x, SHARPE_LINES, ".2f") == text


@cache
def _judged_case() -> tuple[Trials, MarketData]:
    # 20 unrelated settings, enough to judge PBO and DSR (D041), along an ordered axis
    data = synthetic_market(n=2600, seed=3)
    grid = Grid.of({"seed": list(range(20))}, {"ticker": "SPY", "hold": 5})
    return run_grid("random_signal", grid, data, processes=1), data


def _replacing(
    make: Callable[..., Any], change: Callable[[Any], dict[str, Any]]
) -> Callable[..., Any]:
    """`make` with some fields of its result changed."""

    def patched(*args: Any, **kwargs: Any) -> Any:
        out = make(*args, **kwargs)
        return replace(out, **change(out))

    return patched


def _scale_to_efficiency(wf: Any) -> dict[str, Any]:
    assert wf.is_return > 0
    return {"returns": wf.returns * (0.4996 * wf.is_return / wf.oos_return)}


def _shift_to_sharpe(wf: Any) -> dict[str, Any]:
    r = wf.returns
    return {"returns": r - r.mean() + 0.004 * r.std() / math.sqrt(ANNUALIZATION)}


@pytest.mark.parametrize(
    ("name", "patch", "check", "words", "verdict"),
    [
        ("deflated_sharpe_ratio", lambda *_: 0.9451495, "deflated_sharpe", "is 94.5%.", "yellow"),
        (
            "probabilistic_sharpe_ratio",
            lambda *_: 0.9999965,
            "track_record",
            "is just under 100%;",
            "green",
        ),
        (
            "cscv",
            _replacing(cscv, lambda r: {"logits": np.where(np.arange(12_870) < 1_292, -1.0, 1.0)}),
            "pbo",
            "In just over 10% of",
            "yellow",
        ),
        (
            "walk_forward",
            _replacing(walk_forward, _scale_to_efficiency),
            "walk_forward",
            "it kept just under 50% of",
            "yellow",
        ),
        (
            "sensitivity",
            _replacing(sensitivity, lambda s: {"mean": 0.7496 * s.best_sharpe}),
            "sensitivity",
            "keep just under 75% of",
            "yellow",
        ),
        (
            "holdout",
            _replacing(holdout, lambda h: {"oos_sharpe": 0.004}),
            "holdout",
            "to 0.004 over",
            "yellow",
        ),
        (
            "holdout",
            _replacing(holdout, lambda h: {"oos_sharpe": -0.004}),
            "holdout",
            "to -0.004 over",
            "red",
        ),
        (
            "walk_forward",
            _replacing(walk_forward, _shift_to_sharpe),
            "walk_forward",
            "Sharpe ratio was 0.004.",
            "yellow",
        ),
        (
            "purged_cv",
            _replacing(
                purged_cv,
                lambda cv: {"folds": tuple(replace(f, test_sharpe=0.004) for f in cv.folds)},
            ),
            "purged_cv",
            "Sharpe ratio of 0.004 on",
            "yellow",
        ),
        (
            "sensitivity",
            _replacing(sensitivity, lambda s: {"best_sharpe": 0.004, "mean": 0.004}),
            "sensitivity",
            "Sharpe ratio of 0.004 on",
            "green",
        ),
    ],
)
def test_summaries_do_not_round_onto_a_threshold(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    patch: Callable[..., Any],
    check: str,
    words: str,
    verdict: str,
) -> None:
    monkeypatch.setattr(report_module, name, patch)
    trials, data = _judged_case()
    result = getattr(build_report(trials, data, "SPY", SETTINGS).checks, check)
    assert words in result.summary
    assert result.verdict == verdict


def test_negative_retention_states_both_sharpe_ratios(monkeypatch: pytest.MonkeyPatch) -> None:
    patch = _replacing(sensitivity, lambda s: {"mean": -1.5 * s.best_sharpe})
    monkeypatch.setattr(report_module, "sensitivity", patch)
    trials, data = _judged_case()
    check = build_report(trials, data, "SPY", SETTINGS).checks.sensitivity
    assert check is not None
    best = check.metrics.best_sharpe
    assert check.metrics.retention is not None and check.metrics.retention < 0
    assert check.summary == (
        f"Settings next to the best one have a mean Sharpe ratio of {-1.5 * best:.2f}, "
        f"against {best:.2f} for the best one."
    )
    assert check.verdict == "red"


def _figure(text: str) -> float:
    """A stated figure, with "just under" or "just over" as a nudge below or above it."""
    nudge = {"under": -1e-9, "over": 1e-9}
    words = text.split()
    return float(words[-1]) + (nudge[words[1]] if words[0] == "just" else 0.0)


@pytest.mark.parametrize("gap", [-0.08, -0.03, -0.001, 0.0, 0.001, 0.03, 0.08])
def test_minimum_backtest_length_and_sample_compare_as_the_verdict_does(
    monkeypatch: pytest.MonkeyPatch, gap: float
) -> None:
    trials, data = _judged_case()
    years = len(trials.returns) / ANNUALIZATION
    monkeypatch.setattr(report_module, "min_backtest_length", lambda *_: years + gap)
    check = build_report(trials, data, "SPY", SETTINGS).checks.min_backtest_length
    found = re.search(r"shorter than (.+) years; this backtest covers (.+)\.$", check.summary)
    assert found is not None
    needed, covers = (_figure(g) for g in found.groups())
    assert check.verdict == ("red" if gap > 0 else "green")
    assert needed > covers if gap > 0 else needed <= covers
