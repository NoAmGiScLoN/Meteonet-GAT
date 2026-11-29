"""Tests de scripts/run_jetson_targets.sh : syntaxe bash et options de target_build.py existantes."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "run_jetson_targets.sh"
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
def test_every_target_build_flag_used_by_the_script_exists():
    help_text = subprocess.run([sys.executable, str(ROOT / "src" / "target_build.py"), "--help"], capture_output=True,
                               text=True, check=True, env={**os.environ, "PYTHONPATH": str(ROOT / "src")}).stdout
    used = _flags_after("src/target_build.py")
    assert used and used <= set(FLAG.findall(help_text))


def _run_env_check(tmp_path, extra_pythonpath: str | None = None) -> subprocess.CompletedProcess:
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "PY": sys.executable, 
           "STAGES": "aucune", "OUT": str(tmp_path / "out")}  # étape inconnue : aucune étape lancée
    if extra_pythonpath:
        env["PYTHONPATH"] = extra_pythonpath
    return subprocess.run(["bash", str(SCRIPT)], capture_output=True, text=True, env=env, timeout=120)


@pytest.mark.unit
def test_env_check_passes_with_all_dependencies(tmp_path):
    result = _run_env_check(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "dépendances : OK" in result.stdout


@pytest.mark.unit
def test_env_check_stops_when_pyarrow_is_missing(tmp_path):
    # Arrange : un paquet pyarrow qui échoue à l'import masque le vrai
    stub = tmp_path / "stub" / "pyarrow"
    stub.mkdir(parents=True)
    (stub / "__init__.py").write_text("raise ImportError('pyarrow absent (test)')\n")
    # Act
    result = _run_env_check(tmp_path, extra_pythonpath=str(stub.parent))
    # Assert
    assert result.returncode == 1
    assert "pyarrow" in result.stdout + result.stderr
    assert "=== bilan" not in result.stdout  # arrêt avant toute étape


@pytest.mark.unit
def test_full_run_resumes_and_smoke_overwrites():
    text = SCRIPT.read_text().replace("\\\n", " ")
    full = next(line for line in text.splitlines() if "2 complet" in line)
    assert "--resume" in full and "--overwrite" not in full
    smoke = next(line for line in text.splitlines() if "src/target_build.py" in line and "SMOKE_DAY" in line)
    assert "--overwrite" in smoke and "--smoke-report" in smoke


@pytest.mark.unit
def test_every_gat_eval_flag_used_by_the_script_exists():
    help_text = subprocess.run([sys.executable, str(ROOT / "src" / "gat_eval.py"), "--help"], capture_output=True,
                               text=True, check=True, env={**os.environ, "PYTHONPATH": str(ROOT / "src")}).stdout
    used = _flags_after("src/gat_eval.py")
    assert used and used <= set(FLAG.findall(help_text))
