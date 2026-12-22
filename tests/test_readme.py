"""README's examples run as written and print what it shows."""

import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")


def _block(language: str, containing: str) -> str:
    """README's one code block in `language` that holds `containing`."""
    blocks = re.findall(rf"^```{language}\n(.*?)^```$", README, re.DOTALL | re.MULTILINE)
    (block,) = [b for b in blocks if containing in b]
    return str(block)


def _python(args: list[str], cwd: Path) -> str:
    env = {**os.environ, "MPLBACKEND": "Agg"}
    done = subprocess.run(
        [sys.executable, *args], cwd=cwd, env=env, capture_output=True, text=True, timeout=300
    )
    assert done.returncode == 0 and "UserWarning" not in done.stderr, done.stderr
    return done.stdout


def test_the_examples_of_a_backtest_and_a_search_run_as_the_readme_shows(tmp_path: Path) -> None:
    prices = Path("tests", "data", "XYZ.csv")
    (tmp_path / prices.parent).mkdir(parents=True)
    shutil.copy(ROOT / prices, tmp_path / prices)
    command = shlex.split(_block("bash", "--csv"), comments=True)
    assert command[:3] == ["uv", "run", "python"]
    _python(command[3:], tmp_path)

    code = _block("python", "class AboveAverage")
    (tmp_path / "above_average.py").write_text(code, encoding="utf-8")
    assert _python(["above_average.py"], tmp_path) == _block("text", "cagr")
    assert (tmp_path / "equity.png").stat().st_size > 0

    (tmp_path / "search.py").write_text(_block("python", "run_grid("), encoding="utf-8")
    summary, *tests = _python(["search.py"], tmp_path).splitlines()
    assert "of 8 checks" in summary
    assert [t.split(":")[0] for t in tests] == ["sharpe_difference", "mean_difference"]
