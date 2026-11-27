"""Tests de scripts/run_jetson_nodes.sh : syntaxe bash et options de node_build.py existantes."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "run_jetson_nodes.sh"
FLAG = re.compile(r"(?<![\w-])(--[a-z][a-z0-9-]*)")


def _flags_after(path: str) -> set[str]:
    used: set[str] = set()
    for line in SCRIPT.read_text().replace("\\\n", " ").splitlines():
        if path in line:
            used |= set(FLAG.findall(line.split(path, 1)[1]))
    return used


@pytest.mark.unit
def test_script_is_valid_bash():
    subprocess.run(["bash", "-n", str(SCRIPT)], check=True)


@pytest.mark.unit
def test_every_node_build_flag_used_by_the_script_exists():
    help_text = subprocess.run([sys.executable, str(ROOT / "src" / "node_build.py"), "--help"], capture_output=True,
                               text=True, check=True, env={"PYTHONPATH": str(ROOT / "src")}).stdout
    used = _flags_after("src/node_build.py")
    assert used and used <= set(FLAG.findall(help_text))


@pytest.mark.unit
def test_full_run_resumes_and_smoke_overwrites():
    text = SCRIPT.read_text().replace("\\\n", " ")
    full = next(line for line in text.splitlines() if "2 complet" in line)
    assert "--resume" in full and "--overwrite" not in full
    smoke = next(line for line in text.splitlines() if "src/node_build.py" in line and "SMOKE_DAY" in line)
    assert "--overwrite" in smoke and "--smoke-report" in smoke
