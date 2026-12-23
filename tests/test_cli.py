"""The command `backtest-lab` (D075)."""

import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backtest_lab.cli import main
from backtest_lab.validation import report_schema as rs
from backtest_lab.validation.report_schema import Report
from backtest_lab.validation.returns import read_returns, report_returns


@pytest.fixture
def returns(tmp_path: Path) -> Path:
    """Four settings of fast and slow beside a benchmark."""
    dates = pd.bdate_range("2015-01-01", periods=1600, name="date")
    x = np.random.default_rng(0).normal(0.0004, 0.01, (1600, 5))
    names = [f"fast={f},slow={s}" for f in (5, 10) for s in (50, 100)]
    path = tmp_path / "returns.csv"
    pd.DataFrame(x, dates, [*names, "SPY"]).to_csv(path)
    return path


def _lines(text: str) -> list[str]:
    """The output's lines before they are wrapped."""
    return re.sub(r"\n  (?=\S)", " ", text).splitlines()


def test_report_prints_every_part_and_writes_the_whole(
    returns: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    file = tmp_path / "report.json"
    assert main(["report", str(returns), "--benchmark", "SPY", "--json", str(file)]) == 0
    out = capsys.readouterr().out
    assert max(map(len, out.splitlines())) <= 88
    lines = _lines(out)
    report = report_returns(read_returns(returns), "SPY")
    assert Report.model_validate_json(file.read_text(encoding="utf-8")) == report

    assert lines[0] == "returns.csv: 4 settings on 1,600 shared days, 2015-01-01 to 2021-02-17"
    words = {"green": "pass", "yellow": "borderline", "red": "fail"}
    assert f"Verdict: {words[report.overall.verdict]}. {report.overall.summary}" in lines
    words["not_assessable"] = "not assessable"
    for _, check in report.checks:
        assert check is not None
        assert f"{check.title}: {words[check.verdict]}. {check.summary}" in lines
    best = ",".join(f"{k}={v}" for k, v in report.selected.params.items())
    assert f"Best setting: {best}" in lines
    assert report.benchmark is not None
    ours, theirs = report.selected.metrics, report.benchmark.metrics
    assert f"{ours.sharpe:.2f} {theirs.sharpe:.2f}" in " ".join(out.split())
    assert f"{ours.cagr:.1%} {theirs.cagr:.1%}" in " ".join(out.split())
    assert f"{ours.annual_volatility:.1%} {theirs.annual_volatility:.1%}" in " ".join(out.split())
    assert isinstance(report.benchmark, rs.TestedBenchmark)
    sharpe, mean = (
        report.benchmark.p_values.sharpe_difference,
        report.benchmark.p_values.mean_difference,
    )
    assert f"{sharpe:.3f}" != f"{mean:.3f}"  # an exchange of the two would show
    assert lines[-1] == (
        f"p-values of all settings against SPY: {sharpe:.3f} in Sharpe ratio, {mean:.3f} in mean "
        "return; 0.05 or less is evidence that some setting beats it"
    )


def test_a_p_value_is_never_printed_as_zero(
    returns: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    frame = pd.read_csv(returns, index_col="date")
    frame.iloc[:, 0] += 0.004
    frame.to_csv(returns)
    assert main(["report", str(returns), "--benchmark", "SPY"]) == 0
    line = _lines(capsys.readouterr().out)[-1]
    assert "SPY: below 0.001 in Sharpe ratio, below 0.001 in mean return" in line


def test_two_estimates_of_independent_settings_are_explained(
    returns: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["report", str(returns), "--benchmark", "SPY"]) == 0
    text = " ".join(capsys.readouterr().out.split())
    assert "of the 4 settings tried are independent" in text
    assert "estimated in two ways. The smaller estimate decides whether there are 10" in text


def test_report_says_what_it_leaves_out_and_how_to_get_it(
    returns: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["report", str(returns)]) == 0
    lines = _lines(capsys.readouterr().out)
    assert lines[0].startswith("returns.csv: 5 settings")
    assert lines[1] == (
        "Note: column 'SPY' is read as a setting of the strategy; if it is a benchmark, name it "
        "with --benchmark or leave it out"
    )
    (left_out,) = [line for line in lines if line.startswith("Parameter sensitivity")]
    assert left_out.startswith("Parameter sensitivity: left out. It needs a column named like")
    assert lines[-1] == (
        "All 5 columns are read as settings of the strategy, none as a benchmark. For p-values "
        "against one, name its column with --benchmark"
    )
    assert not any(line.startswith("p-values") for line in lines)


def test_the_options_reach_the_report(returns: Path, tmp_path: Path) -> None:
    frame = pd.read_csv(returns, index_col="date")
    percent, equity, file = (tmp_path / name for name in ("p.csv", "e.csv", "r.json"))
    (frame * 100).to_csv(percent)
    (1 + frame).cumprod().to_csv(equity)
    reports = []
    for args in ([str(returns)], [str(percent), "--percent"], [str(equity), "--equity"]):
        assert main(["report", *args, "--days-per-year", "250", "--json", str(file)]) == 0
        reports.append(Report.model_validate_json(file.read_text(encoding="utf-8")))
    assert [r.sample.n_days for r in reports] == [1600, 1600, 1599]
    assert reports[0].sample.years == 1600 / 250
    volatility = [r.selected.metrics.annual_volatility for r in reports]
    assert volatility == pytest.approx([volatility[0]] * 3, rel=1e-2)


def test_a_note_stands_under_the_first_line(
    returns: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["report", str(returns), "--days-per-year", "365"]) == 0
    captured = capsys.readouterr()
    note = "Note: the file has about 261 rows a year (260 in the year after 20"
    assert _lines(captured.out)[1].startswith(note)
    assert captured.err == ""


@pytest.mark.parametrize("args", [["--benchmark", "QQQ"], ["--equity"], ["missing"]])
def test_a_refusal_is_one_line_that_names_the_file(
    returns: Path, capsys: pytest.CaptureFixture[str], args: list[str]
) -> None:
    file = returns.with_name("missing.csv") if args == ["missing"] else returns
    assert main(["report", str(file), *([] if args == ["missing"] else args)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith(f"{file}: ") and captured.err.count("\n") == 1


def test_a_report_loads_no_server_no_database_and_no_download(returns: Path) -> None:
    code = (
        "import sys; from backtest_lab.cli import main\n"
        f"assert main(['report', {str(returns)!r}, '--benchmark', 'SPY']) == 0\n"
        "print(sorted({'fastapi', 'uvicorn', 'yfinance', 'duckdb'} & set(sys.modules)))"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, encoding="utf-8", check=True
    )
    assert done.stdout.splitlines()[-1] == "[]"


def test_the_command_is_installed() -> None:
    command = Path(sys.executable).with_name("backtest-lab")
    done = subprocess.run([command, "report", "--help"], capture_output=True, encoding="utf-8")
    assert done.returncode == 0 and "--benchmark COLUMN" in done.stdout
