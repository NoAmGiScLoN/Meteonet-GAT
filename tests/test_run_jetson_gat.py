"""Tests de scripts/run_jetson_gat.sh : syntaxe bash, options de gat_train.py existantes, vérification d'environnement."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "run_jetson_gat.sh"
FLAG = re.compile(r"(?<![\w-])(--[a-z][a-z0-9-]*)")


def _script_flags() -> set[str]:
    """Toutes les options du script : il n'appelle que gat_train.py et gat_eval.py."""
    lines = [line for line in SCRIPT.read_text().splitlines() if "git " not in line]  # git rev-parse --short
    return set(FLAG.findall("\n".join(lines)))


@pytest.mark.unit
def test_script_is_valid_bash():
    subprocess.run(["bash", "-n", str(SCRIPT)], check=True)


def _help_flags(script: str) -> set[str]:
    text = subprocess.run([sys.executable, str(ROOT / "src" / script), "--help"], capture_output=True, text=True,
                          check=True, env={**os.environ, "PYTHONPATH": str(ROOT / "src")}).stdout
    return set(FLAG.findall(text))


@pytest.mark.unit
def test_every_flag_used_by_the_script_exists_in_gat_train_or_gat_eval():
    used = _script_flags()
    assert {"--rollout", "--init-from", "--gat-order", "--max-steps", "--checkpoint", "--split", "--no-position"} <= used
    assert used <= _help_flags("gat_train.py") | _help_flags("gat_eval.py")


@pytest.mark.unit
def test_every_stage_is_listed_in_the_header_and_handled():
    text = SCRIPT.read_text()
    for stage in range(6):
        assert re.search(rf"^#\s+{stage}\.", text, re.M), f"étape {stage} absente de l'en-tête"
        assert re.search(rf"^\s+{stage}\) run ", text, re.M), f"étape {stage} non lancée"


def _run_env_check(tmp_path, extra_pythonpath: str | None = None, **extra: str) -> subprocess.CompletedProcess:
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "PY": sys.executable, "STAGES": "aucune", **extra}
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


@pytest.mark.unit
def test_an_unknown_gat_order_stops_the_script(tmp_path):
    # Act
    result = _run_env_check(tmp_path, GAT_ORDER="sideways")
    # Assert
    assert result.returncode == 1 and "GAT_ORDER" in result.stdout + result.stderr


@pytest.mark.unit
def test_each_order_trains_and_evaluates_in_its_own_directory():
    text = SCRIPT.read_text()
    assert 'ORDER_DIR="$RUNS/$GAT_ORDER$SUFFIX"' in text
    for name in ("phase_a", "phase_b", "eval_val"):
        assert f'"$ORDER_DIR/{name}"' in text, name


@pytest.mark.unit
def test_smoke_trains_the_chosen_gat_order():
    body = SCRIPT.read_text().split("smoke() {", 1)[1].split("\n}", 1)[0]
    assert '--gat-order "$GAT_ORDER"' in body and '"$ORDER_DIR/smoke"' in body


@pytest.mark.unit
def test_summary_lists_every_run_and_each_order_against_advection(tmp_path):
    # Arrange : un ancien run au premier niveau, deux ordres, un smoke à ignorer ; références dans « sandwich » seul
    runs = tmp_path / "runs"
    val = pd.DataFrame({"step": [1, 2], "score_k3": [0.8, 0.7], "nrmse_k3": [0.7, 0.6]})
    for run in ("phase_b_mass", "after/phase_b", "sandwich/phase_b", "sandwich/smoke"):
        (runs / run).mkdir(parents=True)
        val.to_csv(runs / run / "val.csv", index=False)
    for order, methods in (("after", ["model"]), ("sandwich", ["model", "advection", "persistence"])):
        (runs / order / "eval_val").mkdir(parents=True)
        pd.DataFrame({"method": methods, "horizon": 3, "nrmse_median": 0.6, "csi_1_mean": 0.4, "csi_10_mean": 0.1,
                      "mass_ratio_median": 0.9}).to_csv(runs / order / "eval_val" / "summary.csv", index=False)
    # Act
    result = _run_env_check(tmp_path, STAGES="5", RUNS=str(runs), PYTHONPATH=str(ROOT / "src"))
    # Assert
    out = result.stdout
    assert result.returncode == 0, out + result.stderr
    for run in ("phase_b_mass", "after/phase_b", "sandwich/phase_b"):
        assert run in out, run
    assert "smoke" not in out.split("=== 5")[1].split("=== bilan")[0]
    assert "mass_ratio_median" in out and "advection" in out and "persistence" not in out


@pytest.mark.unit
def test_an_invalid_position_setting_stops_the_script(tmp_path):
    # Act
    result = _run_env_check(tmp_path, POSITION="2")
    # Assert
    assert result.returncode == 1 and "POSITION" in result.stdout + result.stderr
