"""A report on the returns of any backtester: a column of daily returns for each setting
tried (docs/GUIDE.md, D075)."""

import csv
import math
import re
import warnings
from collections import Counter
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import NoReturn

import numpy as np
import numpy.typing as npt
import pandas as pd

from backtest_lab.data.quality import require_daily
from backtest_lab.engine.backtest import MAX_CASH_RATE
from backtest_lab.engine.metrics import ANNUALIZATION, ZERO_TOL
from backtest_lab.validation import report_schema as rs
from backtest_lab.validation.report import Settings, assemble, walk_forward_check
from backtest_lab.validation.search import Grid, Param
from backtest_lab.validation.snooping import Criterion, compare
from backtest_lab.validation.walk_forward import walk_forward_returns

# What tells returns from an equity curve, percent and fractions apart, measured on 23
# instruments and about 4,900 histories of 1,512 days (D076): the correlation of a value with the
# one before is 0.52 at most for returns and 0.87 at least for curves, and a day's mean move
# is 0.057 at most in fractions.
CURVE_CORRELATION = 0.7
PERCENT_MOVE = 0.08
# From here to PERCENT_MOVE a file can be either, so it is read as it is, with a warning
LARGE_MOVE = 0.035
# Where a note asks about the unit (D077): the middle one of the accounts starts below the first
# and ends above 1, a column moves this many times more or less than the middle one, and a yearly
# return is above the last.
ACCOUNT_START = 0.3
UNITS_APART = 10
YEARLY_RETURN = 4.0
HOLDS = (
    "; a file holds returns as fractions, or in percent with --percent, or the value of an account "
    "with --equity; add 1 to a running return from 0, or 100 in percent, and take 1 from growth "
    "factors"
)
PERCENT = "; if all columns are in percent, add --percent"
# An account that moves on this many days or fewer, all at one end of the file, can look as if it
# jumped from day to day
JUMPS_FROM = 50
# How far the rows of a year may be from the days a year that yearly figures count (D078)
ROWS_TOLERANCE = 0.1

# Names of a benchmark in lower case, without spaces and signs: `Buy & hold`, `^GSPC`
BENCHMARKS = (
    "benchmark bench market buyandhold buyhold bh hold spy voo ivv vti qqq iwm dia acwi urth "
    "sp500 spx gspc ndx nasdaq100 ixic dji djia rut russell2000 msciworld"
)

SWITCHES = (
    " The cost of a switch from one setting to the next is not in these returns, so it is not "
    "charged."
)

type Matrix = npt.NDArray[np.float64]


def read_returns(path: Path) -> pd.DataFrame:
    """The columns of a CSV file by date: the first column holds the dates, whatever its
    name, as YYYY-MM-DD with or without a time, which is cut off. An empty field is NaN."""

    def refuse(where: str, expected: str) -> NoReturn:
        raise ValueError(f"{where}: expected {expected}")

    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        try:
            rows = list(reader)
        except csv.Error as exc:
            raise ValueError(f"line {reader.line_num}: {exc}") from exc
    if not rows:
        refuse("row 1", "a header, got an empty file")
    header = rows[0]
    if any(mark in header[0] for mark in ";\t"):
        refuse("row 1", f"commas between the fields, got {header[0][:40]!r}")
    dates, values = [], []
    for number, row in enumerate(rows[1:], start=2):
        if not row:
            continue
        if len(row) != len(header):
            refuse(
                f"row {number}",
                f"{len(header)} fields as in the header, got {len(row)}; a name with a comma, "
                'such as "fast=10,slow=200", needs quotes',
            )
        try:
            dates.append(datetime.fromisoformat(row[0]).date())
        except ValueError:
            refuse(f"row {number}, column 1", f"a date as YYYY-MM-DD, got {row[0]!r}")
        try:
            values.append([float(v) if v else math.nan for v in row[1:]])
        except ValueError:
            name, text = next(
                (n, v) for n, v in zip(header[1:], row[1:], strict=True) if not _is_number(v)
            )
            refuse(f"row {number}, column {name!r}", f"a number, got {text!r}")
    matrix = np.array(values, dtype=np.float64).reshape(len(dates), len(header) - 1)
    return pd.DataFrame(matrix, index=pd.DatetimeIndex(dates).as_unit("us"), columns=header[1:])


def _is_number(text: str) -> bool:
    try:
        float(text or "nan")
    except ValueError:
        return False
    return True


def read_grid(names: Sequence[str]) -> tuple[Grid, list[int]]:
    """The grid that columns named like `fast=10,slow=200` make, and the column of each of
    its points. Unless each has a parameter's name and a value for the same parameters and
    the columns fill the grid, its one axis is the names."""
    points: list[dict[str, Param]] = []
    for name in names:
        pairs = [part.split("=", 1) for part in name.split(",")]
        points.append({p[0].strip(): _value(p[1].strip()) for p in pairs if len(p) == 2})
        if len(points[-1]) < len(pairs) or list(points[-1]) != list(points[0]):
            return _unnamed(names)
    axes: dict[str, list[Param]] = {}
    for key in points[0]:
        axis = list(dict.fromkeys(point[key] for point in points))
        numbers = [v for v in axis if not isinstance(v, bool | str)]
        axes[key] = [*sorted(numbers)] if len(numbers) == len(axis) else axis
    column = {tuple(point.values()): i for i, point in enumerate(points)}
    if len(column) < len(names) or math.prod(len(v) for v in axes.values()) != len(names):
        return _unnamed(names)
    grid = Grid.of(axes)
    return grid, [column[tuple(point.values())] for point in grid.params()]


def _unnamed(names: Sequence[str]) -> tuple[Grid, list[int]]:
    return Grid.of({"setting": names}), list(range(len(names)))


def _value(text: str) -> Param:
    if text in ("True", "False"):
        return text == "True"
    for kind in (int, float):
        try:
            number = kind(text)
        except ValueError:
            continue
        if math.isfinite(number):
            return number
    return text


def daily_returns(
    values: pd.DataFrame, benchmark: str | None, *, percent: bool, equity: bool
) -> pd.DataFrame:
    """The returns that `values` state, as fractions, on the days all columns share.

    ValueError names what would make a report wrong: dates out of order, a gap, fewer than
    two settings, too few days, rows that are not daily, and values that are percent or an
    equity curve unless the caller says so.
    """
    names = [str(name) for name in values.columns]
    for name, times in Counter(names).items():
        if times > 1:
            raise ValueError(f"{times} columns are named {name!r}; give each setting its own name")
    if not isinstance(values.index, pd.DatetimeIndex):
        raise ValueError("expected dates as the index of the DataFrame")
    dates = values.index.tz_localize(None).normalize()
    if dates.hasnans:
        raise ValueError(f"row {int(dates.isna().argmax()) + 1} has no date")
    back = np.flatnonzero(~(dates[1:] > dates[:-1]))
    if len(back):
        day, before = dates[back[0] + 1], dates[back[0]]
        raise ValueError(
            f"the row of {day:%Y-%m-%d} follows that of {before:%Y-%m-%d}; expected one row per "
            "day, oldest first"
        )
    require_daily(dates)
    if benchmark is not None and benchmark not in names:
        some = ", ".join(map(repr, names[:5])) + (", ..." if len(names) > 5 else "")
        raise ValueError(f"no column is named {benchmark!r}; the file has {some}")
    settings = len(names) - (benchmark is not None)
    if settings < 2:
        raise ValueError(
            f"expected a column for every setting you tried, got {settings}; the checks ask how "
            "much of the best result the search itself explains, so they need the others too"
        )
    x = given = values.to_numpy(dtype=np.float64, na_value=np.nan)

    def refuse(cells: npt.NDArray[np.bool_], expected: str, hint: str = "") -> None:
        """Name the first of `cells`, if there is one."""
        if cells.any():
            row, column = np.argwhere(cells)[0]
            value = "nothing" if math.isnan(x[row, column]) else f"{x[row, column]:g}"
            where = f"{dates[row]:%Y-%m-%d}, column {names[column]!r}"
            raise ValueError(f"{where}: expected {expected}, got {value}{hint}")

    live = ~np.isnan(x)
    started = np.maximum.accumulate(live, axis=0)
    refuse(started & ~live, "a number on every day after the column's first")
    refuse(np.isinf(x), "a finite number")
    if equity:
        refuse(x <= 0, "the value of an account, above 0", HOLDS)
        x, dates, live = x[1:] / x[:-1] - 1, dates[1:], live[:-1]
    elif percent:
        x = x / 100
    for name, any_return in zip(names, live.any(axis=0), strict=True):
        if not any_return:
            raise ValueError(f"column {name!r} holds no returns")
    first = live.argmax(axis=0)
    start = int(first.max())
    x, dates = x[start:], dates[start:]
    if len(x) < (need := Settings().min_days):
        late = f", since {names[int(first.argmax())]!r} starts then" if start else ""
        raise ValueError(
            f"the columns share {len(x):,} days from {dates[0]:%Y-%m-%d}{late}; the checks need "
            f"at least {need:,}"
        )

    _check_form(given[start:], names, percent=percent, equity=equity)
    stated = percent or equity
    refuse(x <= -1, "a return above -1, the loss of everything", HOLDS if stated else PERCENT)
    _check_unit(x, names, stated=stated)
    return pd.DataFrame(x, index=dates, columns=names)


def _check_form(given: Matrix, names: Sequence[str], *, percent: bool, equity: bool) -> None:
    """Refuse values that by their course are not what the option given says they are, and name
    a column that may not be the value of an account."""

    def shown(found: npt.NDArray[np.bool_], looks: str) -> str:
        i = int(found.argmax())
        ends = f"with {given[0, i]:g} on the first day and {given[-1, i]:g} on the last"
        return f"column {names[i]!r} {looks}, {ends}{HOLDS}"

    steady = _correlation(given) > CURVE_CORRELATION
    if equity:
        moves = np.count_nonzero(np.diff(given, axis=0), axis=0)
        jumps = ~steady & (moves > JUMPS_FROM)
        text = "jumps from day to day, as growth factors do and an account does not"
        if jumps.mean() > 0.5:
            raise ValueError(shown(jumps, text))
        if jumps.any():
            warnings.warn(shown(jumps, text), stacklevel=4)
        first, last = np.median(given[[0, -1]], axis=1)
        if (first < ACCOUNT_START and last > 1) or given.max() < 100 * MAX_CASH_RATE:
            i = int((given[0] < ACCOUNT_START).argmax())
            warnings.warn(
                f"column {names[i]!r} starts at {given[0, i]:g}, which is fine for the value of an "
                "account; a running return from 0 needs 1 added, or 100 in percent, and interest "
                "in percent takes --percent in place of --equity",
                stacklevel=4,
            )
        return
    from_one, from_hundred = (np.abs(given / n - 1).mean(axis=0) < PERCENT_MOVE for n in (1, 100))
    factors = ~steady & (from_one | from_hundred)
    if factors.any():
        text = "stays near 1 or 100 without a trend, as growth factors do"
        raise ValueError(shown(factors, text))
    curves = steady & (np.abs(given).mean(axis=0) / (100 if percent else 1) > MAX_CASH_RATE)
    if curves.any():
        text = "stays near its value of the day before, as an account, a running return or interest"
        raise ValueError(shown(curves, f"{text} does"))


def _check_unit(x: Matrix, names: Sequence[str], *, stated: bool) -> None:
    """Refuse returns too large for fractions unless their unit was stated, and name a column
    that may be in another unit."""
    move, spread = np.abs(x).mean(axis=0), x.std(axis=0)
    largest = int(move.argmax())
    moves = f"the daily moves of {names[largest]!r} average {move[largest]:.1%}"
    if move[largest] > PERCENT_MOVE:
        if not stated:
            raise ValueError(
                f"{moves}, too much for returns as fractions{PERCENT}; if they are fractions, "
                "multiply them by 100 and then add it"
            )
        warnings.warn(
            f"{moves}, more than those of a 3x fund or a coin; check the unit{HOLDS}",
            stacklevel=4,
        )
    varied = [i for i in range(len(names)) if spread[i] > ZERO_TOL]
    middle = float(np.median(spread[varied])) if varied else 1.0
    apart = {i: max(spread[i] / middle, middle / spread[i]) for i in varied}
    odd = max(apart, key=apart.__getitem__, default=0)
    if apart.get(odd, 0) > UNITS_APART:
        warnings.warn(
            f"{names[odd]!r} varies by {100 * spread[odd]:.2g}% a day and the column in the middle "
            f"by {100 * middle:.2g}%; all columns need one unit",
            stacklevel=4,
        )
    elif not stated and move[largest] > LARGE_MOVE:
        warnings.warn(f"{moves}{PERCENT}", stacklevel=4)


def _correlation(x: Matrix) -> Matrix:
    """Each column's correlation of a value with the one before; 1 for a constant column."""
    d = x - x.mean(axis=0)
    var = (d * d).sum(axis=0)
    covariance = (d[1:] * d[:-1]).sum(axis=0)
    out: Matrix = np.divide(covariance, var, out=np.ones_like(var), where=var > 0)
    return out


def report_returns(
    returns: pd.DataFrame,
    benchmark: str | None = None,
    *,
    percent: bool = False,
    equity: bool = False,
    days_per_year: int = ANNUALIZATION,
) -> rs.Report:
    """Run every check on `returns`: a row per day, a column of daily returns, as fractions
    after costs, for each setting tried, and a column of the benchmark's if one is named.

    `percent` reads 1.2 as 1.2%, and `equity` reads the values of an account. A setting may
    start later than others, with NaN before; the report uses the days all columns share.
    Columns named like `fast=10,slow=200`, one for each combination, are read as parameters.
    Without them the sensitivity check is None, as the benchmark is without a column for it.
    """
    if days_per_year < 1:
        raise ValueError(f"expected at least one day per year, got {days_per_year}")
    frame = daily_returns(returns, benchmark, percent=percent, equity=equity)
    dates = pd.DatetimeIndex(frame.index)
    yearly = 365.25 * len(dates) / ((dates[-1] - dates[0]).days + 1)
    ends = dates[dates <= dates[-1] - pd.Timedelta(days=365)] + pd.Timedelta(days=365)
    rows = dates.searchsorted(ends, side="right") - np.arange(1, len(ends) + 1)
    since = dates[int(rows.argmin())]
    if (
        yearly > (1 + ROWS_TOLERANCE) * days_per_year
        or rows.min() < (1 - ROWS_TOLERANCE) * days_per_year
    ):
        warnings.warn(
            f"the file has about {yearly:.0f} rows a year ({rows.min()} in the year after "
            f"{since:%Y-%m-%d}) and yearly figures count {days_per_year}; a day without a position "
            "needs a row of 0, and --days-per-year is for a market open on other days",
            stacklevel=2,
        )
    growth = np.expm1(np.log1p(frame).mean() * days_per_year)
    if growth.max() > YEARLY_RETURN:
        warnings.warn(
            f"{growth.idxmax()!r} returns {growth.max():,.0%} a year, which no fund, stock or coin "
            f"has kept up; check the unit{HOLDS}",
            stacklevel=2,
        )
    held = None if benchmark is None else frame.pop(benchmark)
    for name in frame.columns:
        if re.sub(r"[\W_]", "", name).lower() in BENCHMARKS.split():
            warnings.warn(
                f"column {name!r} is read as a setting of the strategy; if it is a benchmark, name "
                "it with --benchmark or leave it out",
                stacklevel=2,
            )
    grid, order = read_grid(list(frame.columns))
    tried = frame.iloc[:, order]
    x = np.asfortranarray(tried.to_numpy(dtype=np.float64))  # as run_grid holds it
    tried = pd.DataFrame(x, index=dates, columns=pd.RangeIndex(len(order)))
    p_values = None
    if held is not None:
        # The mean block, resamples and seed of the README's example and the registered tests
        tests = compare(x, held.to_numpy(), mean_block=10, reps=10_000, seed=0)
        p_values = rs.PValues(
            sharpe_difference=tests[Criterion.SHARPE].spa.consistent,
            mean_difference=tests[Criterion.MEAN].spa.consistent,
        )
    s = Settings(days_per_year=days_per_year)
    walk = walk_forward_returns(
        tried, s.is_days, s.oos_days, anchored=s.anchored, days_per_year=days_per_year
    )
    return assemble(
        tried,
        grid,
        s,
        name="returns",
        tried=tried,
        scope=f" The {len(order)} settings are the columns given; others tried are not counted.",
        walk=walk_forward_check(walk, s, SWITCHES),
        benchmark=held,
        p_values=p_values,
    )
