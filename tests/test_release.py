import os
import subprocess
import sys
import textwrap
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
NOTES_STEP = "- name: The release notes are the CHANGELOG.md section of the tag's version\n"


@pytest.mark.skipif(sys.platform == "win32", reason="the release workflow runs on Linux")
def test_the_release_notes_of_the_current_version_are_not_empty(tmp_path: Path) -> None:
    """release.yml's notes step, run as the workflow runs it for the tag of this version."""
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    workflow = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    step = workflow.split(NOTES_STEP)[1].split("run: |\n")[1]
    script = textwrap.dedent(step.split("\n      - ")[0])
    env = os.environ | {
        "GITHUB_REF_NAME": f"v{pyproject['project']['version']}",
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
