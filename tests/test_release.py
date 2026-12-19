import importlib.metadata
import os
import re
import subprocess
import sys
import textwrap
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
NOTES_STEP = "- name: The release notes are the CHANGELOG.md section of the tag's version\n"


def _version() -> str:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    version: str = pyproject["project"]["version"]
    return version


def _released() -> list[str]:
    """The versions CHANGELOG.md has a section for, newest first."""
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    return re.findall(r"^## \[(\d[^\]]*)\]", changelog, re.MULTILINE)


@pytest.mark.skipif(sys.platform == "win32", reason="the release workflow runs on Linux")
def test_the_release_notes_of_the_current_version_are_not_empty(tmp_path: Path) -> None:
    """release.yml's notes step, run as the workflow runs it for the tag of this version,
    or of the newest release while this is a development version."""
    version = _version()
    if ".dev" in version:
        version = _released()[0]
    workflow = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    step = workflow.split(NOTES_STEP)[1].split("run: |\n")[1]
    script = textwrap.dedent(step.split("\n      - ")[0])
    env = os.environ | {
        "GITHUB_REF_NAME": f"v{version}",
        "RUNNER_TEMP": str(tmp_path),
    }
    done = subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", script],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    assert (tmp_path / "notes.md").read_text(encoding="utf-8").strip()


def _numbers(version: str) -> tuple[int, ...]:
    return tuple(int(n) for n in version.split(".dev")[0].split("."))


def test_unreleased_changes_install_as_a_development_version() -> None:
    """An install of main reports a version above the newest release while CHANGELOG.md
    lists changes under Unreleased, so it cannot pass for that release."""
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    unreleased = changelog.split("## [Unreleased]")[1].split("\n## [")[0]
    version = _version()
    assert importlib.metadata.version("backtest-lab") == version
    if re.search(r"^- ", unreleased, re.MULTILINE):
        assert re.fullmatch(r"\d+\.\d+\.\d+\.dev\d+", version), version
        assert _numbers(version) > _numbers(_released()[0])
