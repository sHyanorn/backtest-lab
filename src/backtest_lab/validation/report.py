"""Credibility report: every check on one set of trials, with a verdict and a
plain-language summary (docs/REPORT.md; thresholds in D022)."""

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import date

import numpy as np
import numpy.typing as npt
import pandas as pd

from backtest_lab.engine.backtest import Costs, run
from backtest_lab.engine.metrics import ANNUALIZATION, drawdown_curve, sharpe, summarize
from backtest_lab.strategies import MarketData, strategy_name
from backtest_lab.validation import report_schema as rs
from backtest_lab.validation.ledger import OtherSweeps
from backtest_lab.validation.pbo import cscv, n_combinations
from backtest_lab.validation.purged_kfold import purged_cv
from backtest_lab.validation.search import Grid, Params, Trials
from backtest_lab.validation.selection import annualize, best_trial, ranking_daily_sharpe
from backtest_lab.validation.sensitivity import heatmap, sensitivity
from backtest_lab.validation.sharpe_stats import (
    SharpeMoments,
    average_correlation,
    deflated_sharpe_ratio,
    effective_trials,
    expected_max_sharpe,
    mean_squared_correlation,
    min_backtest_length,
    min_backtest_length_bound,
    min_track_record_length,
    probabilistic_sharpe_ratio,
    sharpe_moments,
    varying,
)
from backtest_lab.validation.walk_forward import WalkForward, holdout, walk_forward

# Verdict thresholds, fixed before any real-data run (D022)
RETENTION_GREEN = 0.5
PBO_GREEN = 0.10
PBO_RED = 0.30
PROBABILITY_GREEN = 0.95
PROBABILITY_YELLOW = 0.5
SENSITIVITY_GREEN = 0.75
SENSITIVITY_YELLOW = 0.5
# Fewer independent trials than this and a green or yellow PBO or DSR is not a verdict (D041)
MIN_EFFECTIVE_TRIALS = 10
# From this many times the threshold that luck alone gives on, the DSR summary says that the
# settings differ by more than luck usually explains (D072)
CLEAR_SPREAD = 2.0
# The lines each verdict compares a percentage with; a summary keeps the percentage on
# the same side of each, and a probability off 0% and 100% unless it is 0 or 1 (D042)
PBO_LINES = (0.0, PBO_GREEN, PBO_RED, 1.0)
PROBABILITY_LINES = (0.0, PROBABILITY_YELLOW, PROBABILITY_GREEN, 1.0)
EFFICIENCY_LINES = (0.0, RETENTION_GREEN)  # positive OOS return, then the ratio
SENSITIVITY_LINES = (SENSITIVITY_YELLOW, SENSITIVITY_GREEN)
SHARPE_LINES = (0.0,)  # the verdicts ask only whether a Sharpe ratio is positive

_SEVERITY: dict[rs.CheckVerdict, int] = {"green": 0, "yellow": 1, "not_assessable": 1, "red": 2}
_OVERALL: tuple[rs.Verdict, ...] = ("green", "yellow", "red")
_LOGIT_BINS = 20


@dataclass(frozen=True)
class Settings:
    """The registered defaults (D021, D024, D025); the checks themselves have none."""

    holdout_fraction: float = 0.7
    is_days: int = 1260
    oos_days: int = 252
    anchored: bool = False  # nothing sets it, but every report states it
    folds: int = 10
    embargo: int | None = None  # ceil(0.01 T)
    blocks: int = 16
    radius: int = 1
    alpha: float = 0.05
    days_per_year: int = ANNUALIZATION  # no verdict depends on it (D075)

    @property
    def min_days(self) -> int:
        """Aligned days needed for one walk-forward window, two rows per CSCV block and
        one row per fold."""
        return max(self.is_days + self.oos_days, 2 * self.blocks, self.folds)


def retention_verdict(oos: float, ratio: float | None) -> rs.Verdict:
    if not oos > 0 or ratio is None:
        return "red"
    return "green" if ratio >= RETENTION_GREEN else "yellow"


def pbo_verdict(pbo: float) -> rs.Verdict:
    if pbo <= PBO_GREEN:
        return "green"
    return "yellow" if pbo <= PBO_RED else "red"


def probability_verdict(p: float | None) -> rs.Verdict:
    if p is None or not p >= PROBABILITY_YELLOW:
        return "red"
    return "green" if p >= PROBABILITY_GREEN else "yellow"


def min_backtest_verdict(min_years: float | None, years: float) -> rs.Verdict:
    return "green" if min_years is not None and years >= min_years else "red"


def sensitivity_verdict(best: float, retention: float | None, assessable: bool) -> rs.Verdict:
    if not assessable:
        return "yellow"  # no neighbours to compare
    if not best > 0 or retention is None or retention < SENSITIVITY_YELLOW:
        return "red"
    return "green" if retention >= SENSITIVITY_GREEN else "yellow"


def logit_histogram(
    logits: npt.NDArray[np.float64], n_trials: int, bins: int = _LOGIT_BINS
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.float64]]:
    """Counts and edges of an even number of equal bins on [-ln N, ln N], the range of
    the logits.

    The centre edge is exactly 0, and the bins left of it hold the logits at or below 0,
    which PBO counts: a logit of 0 falls in the last of them. The extreme logits are
    +-ln N in exact arithmetic but can round one ulp outside it, where np.histogram
    would drop them, so they are clipped first.
    """
    if bins % 2:
        raise ValueError("need an even number of bins")
    half = bins // 2
    limit = math.log(n_trials)
    edges = np.linspace(-limit, limit, bins + 1)
    edges[half] = 0.0
    clipped = np.clip(logits, -limit, limit)
    below, _ = np.histogram(clipped[clipped <= 0], edges[: half + 1])
    above, _ = np.histogram(clipped[clipped > 0], edges[half:])
    return np.concatenate([below, above]), edges


def enough_trials(fewest: float) -> bool:
    """Whether the smaller estimate of the independent trials lets PBO or DSR pass."""
    return fewest >= MIN_EFFECTIVE_TRIALS


def worst(verdicts: list[rs.CheckVerdict]) -> rs.Verdict:
    """The overall verdict; a check that cannot be assessed counts as yellow."""
    return _OVERALL[max(_SEVERITY[v] for v in verdicts)]


def finite(x: float | None) -> float | None:
    """`x`, or None when it is undefined: reports write NaN and infinity as null (D028)."""
    return float(x) if x is not None and math.isfinite(x) else None


def metrics_model(
    returns: npt.NDArray[np.float64], days_per_year: int = ANNUALIZATION
) -> rs.Metrics:
    m = {k: finite(v) for k, v in summarize(returns, days_per_year).items()}
    return rs.Metrics(
        cagr=m["cagr"],
        annual_volatility=m["annual_volatility"],
        sharpe=m["sharpe"],
        sortino=m["sortino"],
        max_drawdown=m["max_drawdown"],
        calmar=m["calmar"],
    )


def _diff(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else a - b


def _fmt(x: float | None, spec: str = ".2f") -> str:
    return "undefined" if x is None else format(x, spec)


def _side(x: float, line: float) -> int:
    return (x > line) - (x < line)


def stated(x: float | None, lines: Sequence[float], spec: str = ".0%") -> str:
    """`x` formatted with `spec`, or with one more decimal, so that the figure lies on the
    same side of every line as `x` and on a line only when `x` is (D042). A value too
    close to a line for that reads as just under or just over it."""
    if x is None:
        return "undefined"
    kind, digits = spec[-1], int(spec[1:-1])
    scale = 100 if kind == "%" else 1
    for d in (digits, digits + 1):
        text = format(x, f".{d}{kind}")
        shown = float(text.removesuffix("%")) / scale
        if all(_side(shown, line) == _side(x, line) for line in lines):
            return text
    line = min(lines, key=lambda c: abs(x - c))
    return f"just {'under' if x < line else 'over'} {format(line, spec)}"


def _sharpe(x: float | None) -> str:
    return stated(finite(x), SHARPE_LINES, ".2f")


def buy_and_hold(ticker: str, data: MarketData, costs: Costs) -> pd.Series:
    """Net returns of a constant weight of 1 in `ticker`, flat before it lists."""
    close = data.prices.close[ticker]
    weights = pd.Series(1.0, index=close.index).where(close.notna()).to_frame(ticker)
    return run(weights, data.prices, costs).returns


def weekly_curve(
    dates: pd.DatetimeIndex, returns: npt.NDArray[np.float64]
) -> tuple[list[date], rs.Curve]:
    equity, drawdown = drawdown_curve(returns)
    frame = pd.DataFrame({"date": dates, "equity": equity, "drawdown": drawdown})
    weeks = frame.groupby(dates.to_period("W"))
    last = weeks.last()
    curve = rs.Curve(
        equity=[round(float(v), 6) for v in last["equity"]],
        drawdown=[round(float(v), 6) for v in weeks["drawdown"].min()],
    )
    return [d.date() for d in last["date"]], curve


def check_sample(returns: pd.DataFrame, min_days: int) -> None:
    n_days, n_trials = returns.shape
    if n_trials < 2:
        raise ValueError("a report needs at least two trials")
    if n_days < min_days:
        raise ValueError(f"the trials share {n_days} days; these settings need at least {min_days}")


def build_report(
    trials: Trials,
    data: MarketData,
    benchmark: str,
    settings: Settings = Settings(),  # noqa: B008
    others: OtherSweeps | None = None,
) -> rs.Report:
    """Run every check on `trials` and compare the selected trial with buy and hold of
    `benchmark` over the same dates (D021). `data` must have the cash rate the trials
    were run with, which the benchmark and walk-forward analysis earn too (D052).

    `others` holds the other sweeps on the same data, which the API passes; without it,
    those of the ledger `run_grid` recorded the trials in, if any. Their trials join this
    one's in N, the variance of the Sharpe ratios, N-hat and PBO, on the dates all of them
    share (METHODS.md Section 5). The PBO and DSR summaries say which sweeps they count,
    or that they count this one alone when there is no ledger (D055).
    """
    if data.prices.recorded_cash_rate != trials.cash_rate:
        raise ValueError(
            f"the trials were run with the cash rate {trials.cash_rate!r}, the data have "
            f"{data.prices.recorded_cash_rate!r}"
        )
    returns = trials.returns
    check_sample(returns, settings.min_days)
    held = buy_and_hold(benchmark, data, trials.costs).loc[pd.DatetimeIndex(returns.index)]

    # Every trial run on the same data, on the dates all of them share
    if others is None and trials.ledger is not None:
        others = trials.ledger.others(trials, settings.min_days)
    tried = returns
    if others is not None and others.counted:
        tried = pd.concat([returns, *(r for _, r in others.counted)], axis=1, join="inner")
        if len(tried) < settings.min_days:
            raise ValueError(
                f"the trials share {len(tried)} days with those of other sweeps; these "
                f"settings need at least {settings.min_days}"
            )
    walk = walk_forward(
        trials,
        data,
        settings.is_days,
        settings.oos_days,
        anchored=settings.anchored,
        days_per_year=settings.days_per_year,
    )
    return assemble(
        returns,
        trials.grid,
        settings,
        name=strategy_name(trials.strategy),
        tried=tried,
        scope=_scope(others, returns.shape[1], tried, settings.min_days),
        walk=walk_forward_check(walk, settings),
        benchmark=held.rename(f"{benchmark} buy and hold"),
        costs=trials.costs,
        cash_rate=trials.cash_rate,
    )


def assemble(
    returns: pd.DataFrame,
    grid: Grid,
    settings: Settings,
    *,
    name: str,
    tried: pd.DataFrame,
    scope: str,
    walk: rs.WalkForwardCheck,
    benchmark: pd.Series | None,
    p_values: rs.PValues | None = None,
    costs: Costs | None = None,
    cash_rate: float | str | None = None,
) -> rs.Report:
    """The report of `returns`, one column per point of `grid` in its order, whichever way
    they were made (D075). `tried` holds these and every other trial that counts, which
    `scope` names; `benchmark` is a series on the same dates under its name. Returns that
    the engine did not make have no `costs`.
    """
    x = returns.to_numpy(dtype=np.float64)
    n_days, n_trials = x.shape
    dates = pd.DatetimeIndex(returns.index)
    years = n_days / settings.days_per_year
    params = grid.params()
    best = best_trial(x)
    chosen = x[:, best]
    counted = tried.to_numpy(dtype=np.float64)
    n_tried = counted.shape[1]
    moments = sharpe_moments(chosen)
    target = annualize(moments.daily_sharpe, settings.days_per_year)
    daily_sharpe_variance = float(np.var(ranking_daily_sharpe(counted), ddof=1))
    rho, rho_squared = average_correlation(counted), mean_squared_correlation(counted)
    # A trial that never trades adds no independent trial to the floor's count.
    live = varying(counted).shape[1]
    counts = _TrialCounts(
        n_tried,
        by_correlation=effective_trials(rho, n_tried),
        by_eigenvalue=effective_trials(rho_squared, n_tried),
        fewest=min(effective_trials(rho, live), effective_trials(rho_squared, live)),
    )
    annual_sharpe = annualize(ranking_daily_sharpe(x), settings.days_per_year)
    checks = rs.Checks(
        holdout=_holdout_check(returns, params, settings),
        walk_forward=walk,
        purged_cv=_purged_cv_check(returns, settings),
        pbo=_pbo_check(counted, settings, counts, scope),
        deflated_sharpe=_dsr_check(
            moments, daily_sharpe_variance, counts, rho, len(counted), scope, settings
        ),
        track_record=_track_record_check(moments, years, settings),
        min_backtest_length=_min_backtest_check(counts.used, target, years),
        # Returns from elsewhere may name no parameter, which says nothing against them.
        sensitivity=_sensitivity_check(grid, annual_sharpe, best, settings)
        if costs is not None or grid.varied
        else None,
    )
    selected = metrics_model(chosen, settings.days_per_year)
    week_dates, selected_curve = weekly_curve(dates, chosen)
    bench_curve = None
    if benchmark is not None:
        held = benchmark.to_numpy(dtype=np.float64)
        bench_curve = weekly_curve(dates, held)[1]
    against = None if benchmark is None else _benchmark(benchmark, selected, p_values, settings)
    return rs.Report(
        schema_version=rs.SCHEMA_VERSION if costs is not None else rs.RETURNS_VERSION,
        strategy=rs.StrategyInfo(
            name=name,
            fixed=dict(grid.fixed),
            grid={k: list(v) for k, v in grid.axes},
            n_trials=n_trials,
        ),
        sample=rs.Sample(start=dates[0].date(), end=dates[-1].date(), n_days=n_days, years=years),
        costs=None if costs is None else rs.CostInfo.model_validate(asdict(costs)),
        cash_rate=cash_rate,
        selected=rs.Selected(trial=best, params=params[best], metrics=selected),
        benchmark=against,
        overall=_overall(checks, selected, against),
        checks=checks,
        series=rs.Series(
            frequency="weekly",
            dates=week_dates,
            selected=selected_curve,
            benchmark=bench_curve,
        ),
    )


def _benchmark(
    returns: pd.Series, selected: rs.Metrics, p_values: rs.PValues | None, s: Settings
) -> rs.Benchmark:
    m = metrics_model(returns.to_numpy(dtype=np.float64), s.days_per_year)
    difference = rs.Difference(
        sharpe=_diff(selected.sharpe, m.sharpe),
        cagr=_diff(selected.cagr, m.cagr),
        max_drawdown=_diff(selected.max_drawdown, m.max_drawdown),
        annual_volatility=_diff(selected.annual_volatility, m.annual_volatility),
    )
    name = str(returns.name)
    if p_values is None:
        return rs.Benchmark(name=name, metrics=m, difference=difference)
    return rs.TestedBenchmark(name=name, metrics=m, difference=difference, p_values=p_values)


def _holdout_check(returns: pd.DataFrame, params: list[Params], s: Settings) -> rs.HoldoutCheck:
    h = holdout(returns, s.holdout_fraction, s.days_per_year)
    oos_years = int((returns.index >= h.split).sum()) / s.days_per_year
    retention = finite(h.retention)
    kept = f"'s Sharpe ratio went from {_sharpe(h.is_sharpe)} to {_sharpe(h.oos_sharpe)}"
    if finite(h.is_sharpe) is None:
        kept = " had the same return on every day of it, so it has no Sharpe ratio to keep"
    summary = (
        f"Picked on the first {s.holdout_fraction:.0%} of the history, the best setting{kept} over "
        f"the remaining {oos_years:.1f} years."
    )
    return rs.HoldoutCheck(
        title="Holdout split",
        verdict=retention_verdict(h.oos_sharpe, retention),
        summary=summary,
        metrics=rs.HoldoutMetrics(
            split_date=h.split.date(),
            is_sharpe=finite(h.is_sharpe),
            oos_sharpe=finite(h.oos_sharpe),
            retention=retention,
        ),
        details=rs.HoldoutDetails(
            fraction=s.holdout_fraction, trial=h.trial, params=params[h.trial]
        ),
    )


def walk_forward_check(wf: WalkForward, s: Settings, note: str = "") -> rs.WalkForwardCheck:
    """The check of `wf`, with `note` after its summary."""
    efficiency = finite(wf.efficiency)
    oos_sharpe = finite(sharpe(wf.returns, days_per_year=s.days_per_year))
    window = "an expanding window" if s.anchored else f"the previous {s.is_days} days"
    if efficiency is None:
        kept = "the in-sample return was not positive, so efficiency is undefined"
    else:
        kept = f"it kept {stated(efficiency, EFFICIENCY_LINES)} of the in-sample return rate"
    summary = (
        f"Re-picking the best setting every {s.oos_days} days on {window} and trading it on "
        f"the next period, {kept}; the out-of-sample Sharpe ratio was {_sharpe(oos_sharpe)}."
    )
    return rs.WalkForwardCheck(
        title="Walk-forward analysis",
        verdict=retention_verdict(wf.oos_return, efficiency),
        summary=summary + note,
        metrics=rs.WalkForwardMetrics(
            n_windows=len(wf.windows),
            is_return=wf.is_return,
            oos_return=wf.oos_return,
            efficiency=efficiency,
            oos_sharpe=oos_sharpe,
        ),
        details=rs.WalkForwardDetails(
            is_days=s.is_days,
            oos_days=s.oos_days,
            anchored=s.anchored,
            windows=[
                rs.WalkForwardWindow(
                    is_start=w.is_start.date(),
                    oos_start=w.oos_start.date(),
                    oos_end=w.oos_end.date(),
                    trial=w.trial,
                    is_sharpe=finite(w.is_sharpe),
                    oos_sharpe=finite(w.oos_sharpe),
                )
                for w in wf.windows
            ],
        ),
    )


def _purged_cv_check(returns: pd.DataFrame, s: Settings) -> rs.PurgedCVCheck:
    cv = purged_cv(returns, s.folds, s.embargo, s.days_per_year)
    retention = finite(cv.retention)
    summary = (
        f"Picking the best setting on {s.folds - 1} of {s.folds} folds, with overlapping and "
        f"embargoed days removed, gave an average Sharpe ratio of {_sharpe(cv.score)} on the "
        f"held-out fold, against {_sharpe(cv.train_score)} on the folds it was picked on."
    )
    return rs.PurgedCVCheck(
        title="Purged cross-validation",
        verdict=retention_verdict(cv.score, retention),
        summary=summary,
        metrics=rs.PurgedCVMetrics(
            folds=s.folds,
            embargo_days=cv.embargo,
            cv_sharpe=cv.score,
            train_sharpe=cv.train_score,
            retention=retention,
        ),
        details=rs.PurgedCVDetails(
            folds=[
                rs.PurgedCVFold(
                    test_start=f.test_start.date(),
                    test_end=f.test_end.date(),
                    n_train=f.n_train,
                    trial=f.trial,
                    train_sharpe=finite(f.train_sharpe),
                    test_sharpe=finite(f.test_sharpe),
                )
                for f in cv.folds
            ]
        ),
    )


@dataclass(frozen=True)
class _TrialCounts:
    """The trials run and the two estimates of how many are independent (METHODS.md
    Section 5)."""

    n_trials: int
    by_correlation: float
    by_eigenvalue: float
    fewest: float  # the smaller estimate over the trials whose returns vary

    @property
    def used(self) -> float:
        """The larger estimate: the higher DSR threshold and the longer MinBTL."""
        return max(self.by_correlation, self.by_eigenvalue)

    def judge(self, verdict: rs.Verdict, summary: str) -> tuple[rs.CheckVerdict, str]:
        """A check's verdict and summary. With too few trials the check is lenient, so a
        pass is withheld; a fail still counts."""
        if verdict == "red" or enough_trials(self.fewest):
            return verdict, summary
        shown = math.floor(10 * self.fewest) / 10  # 9.97 must not read as the 10 required
        return "not_assessable", (
            f"Only about {shown:.1f} of the {self.n_trials} settings tried are independent; "
            f"this check needs at least {MIN_EFFECTIVE_TRIALS}."
        )


def _sweeps(n: int) -> str:
    return f"{n} other sweep" if n == 1 else f"{n} other sweeps"


def _scope(others: OtherSweeps | None, n_own: int, shared: pd.DataFrame, min_days: int) -> str:
    """The sentences that say which sweeps the settings counted come from, and which
    other sweeps they leave out (D055)."""
    alone = f" The {n_own} settings are this sweep's alone"
    if others is None:
        return f"{alone}, since no ledger of other sweeps was given."
    if others.counted:
        n, dates = shared.shape[1], pd.DatetimeIndex(shared.index)
        listed = "; ".join(f"sweep {i}: {r.shape[1]}" for i, r in others.counted)
        text = (
            f" The {n} settings are this sweep's {n_own} and {n - n_own} from "
            f"{_sweeps(len(others.counted))} on the same data ({listed}), compared on the "
            f"{len(dates):,} days from {dates[0].date()} to {dates[-1].date()} that all {n} share."
        )
    elif others.short or others.deleted:
        text = f"{alone}."
    else:
        return f"{alone}; no other sweep on the same data adds any."
    if others.short:
        listed = "; ".join(f"sweep {i}: {k} settings, {d:,} days" for i, k, d in others.short)
        text += (
            f" It does not count {_sweeps(len(others.short))} that "
            f"{'shares' if len(others.short) == 1 else 'share'} fewer than the {min_days:,} "
            f"days a report needs ({listed})."
        )
    if others.deleted:
        listed = "; ".join(f"sweep {i}: {k}" for i, k in others.deleted)
        text += (
            f" The count may leave out up to {sum(k for _, k in others.deleted)} settings of "
            f"{_sweeps(len(others.deleted))} whose results were deleted ({listed})."
        )
    return text


def _pbo_check(
    x: npt.NDArray[np.float64], s: Settings, trials: _TrialCounts, scope: str
) -> rs.PBOCheck:
    result = cscv(x, s.blocks)
    counts, edges = logit_histogram(result.logits, result.n_trials)
    combos = n_combinations(s.blocks)
    summary = (
        f"In {stated(result.pbo, PBO_LINES)} of {combos:,} ways to split the history into two "
        f"halves, the best of {result.n_trials} settings on one half ranked in the bottom half "
        "on the other."
    )
    verdict, summary = trials.judge(pbo_verdict(result.pbo), summary)
    return rs.PBOCheck(
        title="Probability of backtest overfitting",
        verdict=verdict,
        summary=summary + scope,
        metrics=rs.PBOMetrics(
            pbo=result.pbo,
            n_combinations=combos,
            n_blocks=s.blocks,
            degradation_slope=finite(result.degradation_slope),
            prob_oos_loss=result.prob_oos_loss,
        ),
        details=rs.PBODetails(
            logits=rs.Histogram(edges=[float(e) for e in edges], counts=[int(c) for c in counts])
        ),
    )


def _dsr_check(
    m: SharpeMoments,
    daily_sharpe_variance: float,
    trials: _TrialCounts,
    rho: float,
    days: int,
    scope: str,
    s: Settings,
) -> rs.DeflatedSharpeCheck:
    n_eff = trials.used
    low, high = sorted((trials.by_correlation, trials.by_eigenvalue))
    dsr = finite(
        deflated_sharpe_ratio(
            m.daily_sharpe, daily_sharpe_variance, n_eff, m.n, m.skewness, m.kurtosis
        )
    )
    sr0 = annualize(expected_max_sharpe(n_eff, daily_sharpe_variance), s.days_per_year)
    # The same with the variance that settings of one true Sharpe ratio would show
    luck = annualize(expected_max_sharpe(n_eff, (1 - rho) / days), s.days_per_year)
    clear = sr0 > CLEAR_SPREAD * luck
    bar = (
        f"bar of {sr0:.2f}" if clear else f"{sr0:.2f} expected from the luckiest of them by chance"
    )
    summary = (
        f"With {trials.n_trials} settings tried ({low:.0f} to {high:.0f} independent by two "
        f"estimates; the larger is used), the chance that the selected setting's true Sharpe "
        f"ratio beats the {bar} is {stated(dsr, PROBABILITY_LINES)}."
    )
    if clear:
        summary += (
            " The settings differ by more than luck usually explains, which raises the bar: luck "
            f"alone would put it at {luck:.2f}."
        )
    verdict, summary = trials.judge(probability_verdict(dsr), summary)
    return rs.DeflatedSharpeCheck(
        title="Deflated Sharpe ratio",
        verdict=verdict,
        summary=summary + scope,
        metrics=rs.DeflatedSharpeMetrics(
            dsr=dsr,
            sharpe=finite(annualize(m.daily_sharpe, s.days_per_year)),
            expected_max_sharpe=sr0,
            n_trials=trials.n_trials,
            n_effective=n_eff,
            n_effective_correlation=trials.by_correlation,
            n_effective_eigenvalue=trials.by_eigenvalue,
            average_correlation=rho,
            sharpe_variance=daily_sharpe_variance,
            skewness=finite(m.skewness),
            kurtosis=finite(m.kurtosis),
        ),
    )


def _track_record_check(m: SharpeMoments, years: float, s: Settings) -> rs.TrackRecordCheck:
    psr = finite(probabilistic_sharpe_ratio(m.daily_sharpe, 0.0, m.n, m.skewness, m.kurtosis))
    trl = finite(min_track_record_length(m.daily_sharpe, 0.0, m.skewness, m.kurtosis, s.alpha))
    trl_years = None if trl is None else trl / s.days_per_year
    if trl_years is None:
        need = "its Sharpe ratio is not positive, so no amount of data would establish skill"
    else:
        need = f"{trl_years:.1f} years would be enough for {1 - s.alpha:.0%} confidence"
    summary = (
        f"Ignoring how many settings were tried, the chance that the selected setting's true "
        f"Sharpe ratio is above zero is {stated(psr, PROBABILITY_LINES)}; {need}."
    )
    return rs.TrackRecordCheck(
        title="Probabilistic Sharpe ratio",
        verdict=probability_verdict(psr),
        summary=summary,
        metrics=rs.TrackRecordMetrics(
            psr=psr,
            sharpe=finite(annualize(m.daily_sharpe, s.days_per_year)),
            min_track_record_years=trl_years,
            years=years,
            alpha=s.alpha,
        ),
    )


def _min_backtest_check(n_eff: float, target: float, years: float) -> rs.MinBacktestCheck:
    min_years = finite(min_backtest_length(n_eff, target))
    bound = finite(min_backtest_length_bound(n_eff, target)) if target > 0 else None
    if min_years is None:
        summary = (
            "The selected setting's Sharpe ratio is not positive, so no length of data supports it."
        )
    else:
        covers = stated(years, (min_years,), ".1f")
        # Stated on the same side of the stated length as of the sample, so the two
        # figures compare as the verdict does (D042).
        sample = (years,) if covers.startswith("just") else (float(covers),)
        summary = (
            f"With about {n_eff:.0f} independent settings tried, luck alone produces a best "
            f"Sharpe ratio of {_sharpe(target)} in samples shorter than "
            f"{stated(min_years, sample, '.1f')} years; this backtest covers {covers}."
        )
    return rs.MinBacktestCheck(
        title="Minimum backtest length",
        verdict=min_backtest_verdict(min_years, years),
        summary=summary,
        metrics=rs.MinBacktestMetrics(
            min_backtest_years=min_years,
            upper_bound_years=bound,
            years=years,
            target_sharpe=finite(target),
            n_effective=n_eff,
        ),
    )


def _sensitivity_check(
    grid: Grid, annual_sharpe: npt.NDArray[np.float64], best: int, s: Settings
) -> rs.SensitivityCheck:
    result = sensitivity(annual_sharpe, grid, best, s.radius)
    axes = grid.varied[:2]
    retention = finite(result.retention)
    assessable = bool(result.neighbours)
    if not assessable:
        summary = (
            "No ordered parameter takes more than one value, so there are no neighbouring "
            "settings to compare."
        )
    elif result.best_sharpe <= 0:
        summary = "The best setting's Sharpe ratio is not positive."
    elif retention is not None and retention < 0:
        # A negative share of a positive Sharpe ratio reads as nonsense; state both ratios.
        summary = (
            f"Settings next to the best one have a mean Sharpe ratio of "
            f"{_sharpe(result.mean)}, against {_sharpe(result.best_sharpe)} for the best one."
        )
    else:
        summary = (
            f"Settings next to the best one keep {stated(retention, SENSITIVITY_LINES)} of its "
            f"Sharpe ratio of {_sharpe(result.best_sharpe)} on average."
        )
    return rs.SensitivityCheck(
        title="Parameter sensitivity",
        verdict=sensitivity_verdict(result.best_sharpe, retention, assessable),
        summary=summary,
        metrics=rs.SensitivityMetrics(
            best_sharpe=result.best_sharpe,
            neighbour_mean=finite(result.mean),
            neighbour_std=finite(result.std),
            retention=retention,
            n_neighbours=len(result.neighbours),
            radius=s.radius,
        ),
        details=rs.SensitivityDetails(
            heatmap=_heatmap(annual_sharpe, grid, best, result.neighbours, axes) if axes else None
        ),
    )


def _heatmap(
    annual_sharpe: npt.NDArray[np.float64],
    grid: Grid,
    best: int,
    near: tuple[int, ...],
    axes: tuple[str, ...],
) -> rs.Heatmap:
    hm = heatmap(annual_sharpe, grid, best, axes)
    cells = {int(t): rs.Cell(x=c, y=r) for (r, c), t in np.ndenumerate(hm.trials)}
    return rs.Heatmap(
        x=rs.Axis(name=axes[0], values=list(hm.axis_values[0])),
        y=rs.Axis(name=axes[1], values=list(hm.axis_values[1])) if len(axes) == 2 else None,
        sharpe=[[float(v) for v in row] for row in hm.sharpe],
        trials=[[int(t) for t in row] for row in hm.trials],
        best=cells[best],
        neighbours=[cells[t] for t in near if t in cells],
    )


def overall_summary(
    checks: rs.Checks,
    p_values: str = "the p-values against buy and hold tell more (docs/GUIDE.md, The p-values)",
) -> tuple[rs.Verdict, str]:
    """The overall verdict and the sentence naming the checks behind it; `p_values` says
    what tells more when PBO alone falls short."""
    items: list[rs.Check] = [check for _, check in checks if check is not None]
    verdict = worst([c.verdict for c in items])

    def titled(v: rs.CheckVerdict) -> tuple[int, str]:
        titles = [c.title for c in items if c.verdict == v]
        return len(titles), ", ".join(titles)

    # PBO is high as well when all settings are about equally good (METHODS.md Section 4)
    pbo_alone = checks.pbo.verdict == verdict and all(
        _SEVERITY[c.verdict] < _SEVERITY[verdict] for c in items if c is not checks.pbo
    )
    advice = "treat the selected setting's performance with caution."
    cause = "the selected setting's performance may well be an artefact of the parameter search."
    if pbo_alone:
        advice = cause = (
            f"in {stated(checks.pbo.metrics.pbo, PBO_LINES)} of the ways to split the history into "
            "two halves, the best setting of one half ranked in the lower half of the settings on "
            f"the other. The settings may be equally good or equally lucky, and {p_values}."
        )
    if verdict == "green":
        summary = (
            "Every check passes: the selected setting's performance is unlikely to be an "
            "artefact of the parameter search."
        )
    elif verdict == "yellow":
        (b, borderline), (u, unassessed) = titled("yellow"), titled("not_assessable")
        verb = "is" if b == 1 else "are"
        parts = [f"{b} of {len(items)} {verb} borderline ({borderline})"] if b else []
        if u:
            of_all = "" if b else f"of {len(items)} "
            parts.append(f"{u} {of_all}cannot be assessed ({unassessed})")
        summary = f"No check fails, but {' and '.join(parts)}: {advice}"
    else:
        n, failed = titled("red")
        summary = f"{n} of {len(items)} checks {'fails' if n == 1 else 'fail'} ({failed}): {cause}"
    return verdict, summary


def _overall(checks: rs.Checks, selected: rs.Metrics, benchmark: rs.Benchmark | None) -> rs.Overall:
    if benchmark is None:
        more = "p-values against a benchmark would tell more"
        verdict, summary = overall_summary(checks, more)
        return rs.Overall(verdict=verdict, summary=summary, benchmark_summary=None)
    if isinstance(benchmark, rs.TestedBenchmark):
        more = f"the p-values against {benchmark.name} tell more"
        verdict, summary = overall_summary(checks, more)
    else:
        verdict, summary = overall_summary(checks)
    bench = benchmark.metrics
    benchmark_summary = (
        "The checks ask whether the result could come from the search alone, not whether it "
        f"beats the market: over the same dates the selected setting's Sharpe ratio was "
        f"{_fmt(selected.sharpe)} against {_fmt(bench.sharpe)} for {benchmark.name}, and its "
        f"annual return {_fmt(selected.cagr, '.1%')} against {_fmt(bench.cagr, '.1%')}."
    )
    return rs.Overall(verdict=verdict, summary=summary, benchmark_summary=benchmark_summary)
