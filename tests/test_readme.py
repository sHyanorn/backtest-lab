"""The examples of README and docs/GUIDE.md run as written and print what they show."""

import os
import re
import shlex
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pandas as pd
import pytest

from backtest_lab.cli import main
from backtest_lab.validation.returns import read_returns

ROOT = Path(__file__).parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
GUIDE = (ROOT / "docs" / "GUIDE.md").read_text(encoding="utf-8")


def test_the_links_of_the_readme_work_on_pypi() -> None:
    """PyPI shows README.md without the repository around it, so a relative link leads nowhere."""
    links = re.findall(r"\]\(([^)]*)\)", README)
    assert links and [link for link in links if not link.startswith("https://")] == []


def _block(document: str, language: str, containing: str) -> str:
    """The document's one code block in `language` that holds `containing`."""
    blocks = re.findall(rf"^```{language}\n(.*?)^```$", document, re.DOTALL | re.MULTILINE)
    (block,) = [b for b in blocks if containing in b]
    return str(block)


def _python(args: list[str], cwd: Path) -> str:
    env = {**os.environ, "MPLBACKEND": "Agg"}
    done = subprocess.run(
        [sys.executable, *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        encoding="utf-8",
        timeout=300,
    )
    assert done.returncode == 0 and "UserWarning" not in done.stderr, done.stderr
    return done.stdout


def test_the_command_prints_what_the_readme_shows(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _, download, command = _block(README, "bash", "--benchmark").splitlines()
    monkeypatch.chdir((ROOT / download.split("/main/")[1]).parent)
    assert main(shlex.split(command)[1:]) == 0
    first, last = _block(README, "text", "Verdict").split("...\n")
    printed = capsys.readouterr().out
    assert printed.startswith(first) and printed.endswith(last)


def test_the_examples_run_as_the_readme_and_the_guide_show(tmp_path: Path) -> None:
    def run(name: str, document: str, containing: str) -> str:
        code = _block(document, "python", containing)
        (tmp_path / name).write_text(code, encoding="utf-8")
        return _python([name], tmp_path)

    download, load = _block(README, "bash", "--csv").splitlines()
    shutil.copy(ROOT / download.split("/main/")[1], tmp_path)
    command = shlex.split(load, comments=True)
    assert command[0] == "python"
    _python(command[1:], tmp_path)

    run("above_average.py", README, "class AboveAverage")
    assert run("search.py", README, "run_grid(") == _block(README, "text", "sharpe_difference")

    single = run("one_backtest.py", GUIDE, "AboveAverage(), data, Costs()")
    assert single == _block(GUIDE, "text", "0.147")
    assert run("with_stop.py", GUIDE, "class WithStop") == _block(GUIDE, "text", "direction")
    assert (tmp_path / "equity.png").stat().st_size > 0

    checks = run("checks.py", GUIDE, "report.checks").splitlines(keepends=True)
    assert len(checks) == 8
    assert "".join(checks[:2]) == _block(GUIDE, "text", "Holdout split")
    assert (tmp_path / "report.json").stat().st_size > 0

    # The equal weight of the guide is buy and hold when the data hold one ticker.
    several = f"""{_block(README, "python", "run_grid(").split("    report =")[0]}
{textwrap.indent(_block(GUIDE, "python", "equal ="), "    ")}
    assert (held == buy_and_hold("XYZ", data, trials.costs)[trials.returns.index]).all()
"""
    (tmp_path / "several.py").write_text(several, encoding="utf-8")
    _python(["several.py"], tmp_path)

    # The file the README reports on holds the returns of its own search.
    served = f"""{_block(README, "python", "run_grid(").split("    report =")[0]}
    held = buy_and_hold("XYZ", data, trials.costs)[trials.returns.index]
    names = [f"days={{p['days']}}" for p in trials.params]
    frame = trials.returns.set_axis(names, axis=1).assign(XYZ=held)
    frame.round(5).to_csv("returns.csv", index_label="date")
"""
    (tmp_path / "served.py").write_text(served, encoding="utf-8")
    _python(["served.py"], tmp_path)
    made, kept = (read_returns(d / "returns.csv") for d in (tmp_path, ROOT / "tests" / "data"))
    pd.testing.assert_frame_equal(made, kept, check_exact=False, rtol=0, atol=1.1e-5)
