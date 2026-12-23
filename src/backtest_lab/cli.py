"""The command `backtest-lab`."""

import argparse
import sys
import textwrap
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from backtest_lab.validation.report_schema import Report

WIDTH = 88
VERDICTS = {
    "green": "pass",
    "yellow": "borderline",
    "red": "fail",
    "not_assessable": "not assessable",
}


def _text(report: "Report", source: str, notes: Sequence[str]) -> str:
    from backtest_lab.validation.report import stated
    from backtest_lab.validation.report_schema import TestedBenchmark

    sample, best, held = report.sample, report.selected, report.benchmark
    checks = [check for _, check in report.checks if check is not None]
    lines = [
        f"{source}: {report.strategy.n_trials} settings on {sample.n_days:,} shared days, "
        f"{sample.start} to {sample.end}",
        *notes,
        "",
        f"Verdict: {VERDICTS[report.overall.verdict]}. {report.overall.summary}",
        "",
        *(f"{check.title}: {VERDICTS[check.verdict]}. {check.summary}" for check in checks),
    ]
    if any(check.verdict == "not_assessable" for check in checks):
        lines.append(
            "Independent settings are estimated in two ways. The smaller estimate decides whether "
            "there are 10; the larger sets the bar of the deflated Sharpe ratio and the minimum "
            "backtest length."
        )
    if report.checks.sensitivity is None:
        lines.append(
            "Parameter sensitivity: left out. It needs a column named like fast=10,slow=200 for "
            "every combination of the values."
        )
    params = best.params
    name = ",".join(f"{k}={v}" for k, v in params.items())
    if list(params) == ["setting"]:  # the columns name no parameters
        name = str(params["setting"])
    columns = [("best setting", best.metrics)] + ([(held.name, held.metrics)] if held else [])
    lines += ["", f"Best setting: {name}"]
    lines.append(f"{'':<17}" + "".join(f"  {title:>12}" for title, _ in columns))
    for figure, field, spec in (
        ("Sharpe ratio", "sharpe", ".2f"),
        ("Yearly return", "cagr", ".1%"),
        ("Yearly volatility", "annual_volatility", ".1%"),
    ):
        values = [getattr(metrics, field) for _, metrics in columns]
        shown = ["undefined" if v is None else format(v, spec) for v in values]
        lines.append(f"{figure:<17}" + "".join(f"  {text:>12}" for text in shown))
    if isinstance(held, TestedBenchmark):
        both = held.p_values.sharpe_difference, held.p_values.mean_difference
        sharpe, mean = ("below 0.001" if p < 0.001 else stated(p, (0.05,), ".3f") for p in both)
        lines.append(
            f"p-values of all settings against {held.name}: {sharpe} in Sharpe ratio, {mean} in "
            "mean return; 0.05 or less is evidence that some setting beats it"
        )
    else:
        lines.append(
            f"All {report.strategy.n_trials} columns are read as settings of the strategy, none as "
            "a benchmark. For p-values against one, name its column with --benchmark"
        )
    return "\n".join(
        textwrap.fill(
            line, WIDTH, subsequent_indent="  ", break_long_words=False, break_on_hyphens=False
        )
        if len(line) > WIDTH
        else line
        for line in lines
    )


def report(args: argparse.Namespace) -> None:
    from backtest_lab.validation.returns import read_returns, report_returns

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        made = report_returns(
            read_returns(args.file),
            args.benchmark,
            percent=args.percent,
            equity=args.equity,
            days_per_year=args.days_per_year,
        )
    if args.json:
        text = made.model_dump_json(indent=2) + "\n"
        args.json.write_text(text, encoding="utf-8", newline="\n")
    print(_text(made, args.file.name, [f"Note: {w.message}" for w in caught]))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="backtest-lab", description="Tests whether a strategy is probably overfit."
    )
    commands = parser.add_subparsers(required=True, metavar="COMMAND")
    command = commands.add_parser(
        "report",
        help="check the daily returns of every setting of a search",
        description="Checks the daily returns, after costs, of every setting of a search.",
    )
    command.set_defaults(run=report)
    command.add_argument(
        "file",
        type=Path,
        metavar="FILE",
        help="a CSV file with the date first, then a column of returns for each setting",
    )
    command.add_argument(
        "--benchmark", metavar="COLUMN", help="the column that holds a benchmark's returns"
    )
    unit = command.add_mutually_exclusive_group()
    unit.add_argument("--percent", action="store_true", help="1.2 in the file is 1.2%%")
    unit.add_argument(
        "--equity", action="store_true", help="the file holds the values of an account"
    )
    command.add_argument(
        "--days-per-year", type=int, default=252, metavar="N", help="252 unless given"
    )
    command.add_argument("--json", type=Path, metavar="FILE", help="write the whole report here")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        args.run(args)
    except OSError as exc:
        # str() quotes the path with repr, which doubles each backslash on Windows.
        print(f"{exc.filename}: {exc.strerror}" if exc.filename else exc, file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"{args.file}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
