"""Tests de scripts/run_jetson_gat.sh : syntaxe bash, options de gat_train.py existantes, vérification d'environnement."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "run_jetson_gat.sh"
FLAG = re.compile(r"(?<![\w-])(--[a-z][a-z0-9-]*)")


def _script_flags() -> set[str]:
    """Toutes les options du script : il n'appelle que gat_train.py (directement ou par ses fonctions)."""
    lines = [line for line in SCRIPT.read_text().splitlines() if "git " not in line]  # git rev-parse --short
    return set(FLAG.findall("\n".join(lines)))


@pytest.mark.unit
def test_script_is_valid_bash():
    subprocess.run(["bash", "-n", str(SCRIPT)], check=True)


@pytest.mark.unit
def test_every_gat_train_flag_used_by_the_script_exists():
    help_text = subprocess.run([sys.executable, str(ROOT / "src" / "gat_train.py"), "--help"], capture_output=True,
                               text=True, check=True, env={**os.environ, "PYTHONPATH": str(ROOT / "src")}).stdout
    used = _script_flags()
    assert {"--rollout", "--init-from", "--gat-order", "--max-steps"} <= used
    assert used <= set(FLAG.findall(help_text))


@pytest.mark.unit
def test_every_stage_is_listed_in_the_header_and_handled():
    text = SCRIPT.read_text()
    for stage in range(6):
        assert re.search(rf"^#\s+{stage}\.", text, re.M), f"étape {stage} absente de l'en-tête"
        assert re.search(rf"^\s+{stage}\) run ", text, re.M), f"étape {stage} non lancée"


def _run_env_check(tmp_path, extra_pythonpath: str | None = None) -> subprocess.CompletedProcess:
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "PY": sys.executable, "STAGES": "aucune"}
    if extra_pythonpath:
        env["PYTHONPATH"] = extra_pythonpath
    return subprocess.run(["bash", str(SCRIPT)], capture_output=True, text=True, env=env, timeout=120)


@pytest.mark.unit
def test_env_check_passes_with_all_dependencies(tmp_path):
    result = _run_env_check(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "dépendances : OK" in result.stdout


@pytest.mark.unit
def test_env_check_stops_when_a_dependency_is_missing(tmp_path):
    # Arrange : un paquet pyarrow qui échoue à l'import masque le vrai
    stub = tmp_path / "stub" / "pyarrow"
    stub.mkdir(parents=True)
    (stub / "__init__.py").write_text("raise ImportError('pyarrow absent (test)')\n")
    # Act
    result = _run_env_check(tmp_path, extra_pythonpath=str(stub.parent))
    # Assert
    assert result.returncode == 1 and "dépendance manquante" in result.stdout + result.stderr
