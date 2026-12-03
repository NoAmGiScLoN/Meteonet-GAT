"""Évaluation des références du prévisionniste, de bout en bout sur un monde synthétique (tracker, nœuds, cibles)."""
import pandas as pd
import pytest

import gat_eval
from gat_world import SPLIT, build_world


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return build_world(tmp_path_factory.mktemp("monde"))


@pytest.fixture(autouse=True)
def _synthetic_lut(monkeypatch, synthetic_lut):
    monkeypatch.setattr(gat_eval, "load_lut", lambda lut_dir, device: synthetic_lut[None, None].to(device))


def _args(root, out, *extra):
    return ["--targets", str(root / "targets"), "--nodes", str(root / "nodes"), "--tracker", str(root / "track"),
            "--split", SPLIT, "--out", str(out), "--device", "cpu", "--burn-in", "2", "--n-origins", "3",
            "--horizons", "1", "3", "--no-exclusion", *extra]


@pytest.mark.unit
def test_eval_scores_every_method_horizon_and_origin(world, tmp_path):
    out = tmp_path / "eval"
    assert gat_eval.main(_args(world, out)) == 0
    frames = pd.read_csv(out / "frames.csv")
    # fenêtre de 2 + 3 - 1 + 3 = 7 cartes au pas de 3 : 14 cartes -> 3 fenêtres, 3 origines chacune
    assert set(frames.method) == {"persistence", "advection", "encoder"}
    assert sorted(frames.horizon.unique()) == [1, 3]
    assert len(frames) == 3 * 3 * 3 * 2
    origins = sorted(pd.to_datetime(frames.origin).unique())
    assert len(origins) == 9 and len(set(origins)) == 9  # chaque origine une seule fois
    assert frames.nrmse.notna().all() and (frames.nrmse >= 0).all()
    summary = pd.read_csv(out / "summary.csv")
    assert {"method", "horizon", "n_frames", "nrmse_median", "csi_1_mean"} <= set(summary.columns)
    cells = pd.read_csv(out / "cells.csv")
    assert set(cells.size_class) <= {"35-49", "50-199", "200-999", "1000-4999", ">=5000"} and len(cells) > 0


@pytest.mark.unit
def test_advection_beats_persistence_on_a_translating_cell(world, tmp_path):
    out = tmp_path / "eval"
    assert gat_eval.main(_args(world, out)) == 0
    s = pd.read_csv(out / "summary.csv").set_index(["method", "horizon"])
    assert s.loc[("advection", 3), "nrmse_mean"] <= s.loc[("persistence", 3), "nrmse_mean"] + 1e-9


@pytest.mark.unit
def test_existing_output_is_refused_without_overwrite_and_max_windows_limits(world, tmp_path):
    out = tmp_path / "eval"
    assert gat_eval.main(_args(world, out, "--max-windows", "1")) == 0
    assert pd.read_csv(out / "frames.csv").window.nunique() == 1
    with pytest.raises(FileExistsError):
        gat_eval.main(_args(world, out))
    assert gat_eval.main(_args(world, out, "--overwrite")) == 0


@pytest.mark.unit
def test_failed_rerun_keeps_previous_results_and_summary_counts_dry_frames(world, tmp_path, monkeypatch):
    out = tmp_path / "eval"
    assert gat_eval.main(_args(world, out)) == 0
    before = (out / "summary.csv").read_text()
    assert "n_dry_frames" in before and "dry_pred_mass_mean" in before

    def boom(*a, **k):
        raise RuntimeError("panne simulée")

    monkeypatch.setattr(gat_eval, "evaluate", boom)
    with pytest.raises(RuntimeError):
        gat_eval.main(_args(world, out, "--overwrite"))
    assert (out / "summary.csv").read_text() == before
