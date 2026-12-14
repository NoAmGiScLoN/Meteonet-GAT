"""Évaluation des références du prévisionniste, de bout en bout sur un monde synthétique (tracker, nœuds, cibles)."""
import dataclasses
import json

import numpy as np
import pandas as pd
import pytest
import torch

import gat_eval
from gat_data import latent_stats
from gat_model import Forecaster, ModelConfig
from gat_world import SPLIT, build_world
from window_data import NodeSource

CPU = torch.device("cpu")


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
    assert set(frames.method) == {"persistence", "advection", "ideal_advection", "encoder"}
    assert sorted(frames.horizon.unique()) == [1, 3]
    assert len(frames) == 3 * 3 * 4 * 2
    assert (frames.n_ideal_matched <= frames.n_origin_cells).all() and frames.n_ideal_matched.sum() > 0
    assert frames.ideal_matched_area_frac.dropna().between(0, 1).all()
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


def _untrained_checkpoint(root, path):
    """best.pt d'un modèle non entraîné (sorties nulles : advection exacte), comme l'écrit gat_train."""
    dims, stats = latent_stats(root / "nodes", keep_day=lambda day: True)
    cfg = ModelConfig(latent_dim=len(dims), d_model=16, src_hidden=8, heads=2, radius_px=40.0)
    torch.manual_seed(0)
    torch.save({"model": Forecaster(cfg).state_dict(), "step": 0, "best_val": 1.0,
                "model_cfg": dataclasses.asdict(cfg), "latent_dims": dims, "latent_mean": stats.mean,
                "latent_std": stats.std}, path)
    return path


@pytest.mark.unit
def test_an_untrained_model_scores_exactly_like_advection(world, tmp_path):
    # Arrange
    out = tmp_path / "eval"
    ck = _untrained_checkpoint(world, tmp_path / "best.pt")
    # Act
    assert gat_eval.main(_args(world, out, "--checkpoint", str(ck))) == 0
    # Assert : mêmes cartes, mêmes scores par carte et par cellule que l'advection
    keys = ["window", "origin", "horizon"]
    frames = pd.read_csv(out / "frames.csv")
    assert set(frames.method) == {"persistence", "advection", "ideal_advection", "encoder", "model"}
    adv = frames[frames.method == "advection"].set_index(keys).sort_index()
    mod = frames[frames.method == "model"].set_index(keys).sort_index()
    assert adv.index.equals(mod.index)
    for col in ("nrmse", "csi_1", "pred_mass"):
        assert np.allclose(mod[col], adv[col], rtol=1e-4, atol=1e-6, equal_nan=True), col
    cells = pd.read_csv(out / "cells.csv")
    adv_c, mod_c = (cells[cells.method == m].reset_index(drop=True) for m in ("advection", "model"))
    assert len(mod_c) == len(adv_c) > 0
    assert np.allclose(mod_c.nrmse, adv_c.nrmse, rtol=1e-4, atol=1e-6, equal_nan=True)
    summary = pd.read_csv(out / "summary.csv")
    assert set(summary.method) == {"persistence", "advection", "ideal_advection", "encoder", "model"}
    config = json.loads((out / "run_config.json").read_text())
    assert config["provenance"]["checkpoint"] == str(ck)


@pytest.mark.unit
@pytest.mark.parametrize("burn_in, n_origins, horizons", [(6, 12, (1, 3, 6)), (2, 3, (1, 3)), (4, 5, (2, 5))])
def test_model_rollout_origins_are_the_evaluated_origins(burn_in, n_origins, horizons):
    # Arrange
    ecfg = gat_eval.EvalConfig(burn_in=burn_in, n_origins=n_origins, horizons=horizons)
    # Act
    wcfg = gat_eval.rollout_config(ecfg)
    # Assert
    assert list(wcfg.origins()) == list(ecfg.origins())
    assert wcfg.length == ecfg.window().length and wcfg.horizon == max(horizons)


@pytest.mark.unit
def test_a_trained_model_predicts_every_origin_and_horizon_with_gates_in_unit_range(world, tmp_path):
    # Arrange : poids non nuls partout (sorties et portes actives)
    trained = gat_eval.load_forecaster(_untrained_checkpoint(world, tmp_path / "best.pt"), CPU)
    torch.manual_seed(1)
    with torch.no_grad():
        for p in trained.model.parameters():
            if not p.abs().sum():
                p.normal_(std=0.3)
    ecfg = gat_eval.EvalConfig(burn_in=2, n_origins=3, horizons=(1, 3))
    start = gat_eval.eval_windows(world / "targets", SPLIT, ecfg, frozenset()).start.iloc[0]
    frames = NodeSource(world / "nodes", world / "track", trained.dims).window(start, ecfg.window().length)
    # Act
    preds = gat_eval.model_predictions(trained, frames, ecfg, CPU)
    # Assert
    assert set(preds) == {(j, k) for j in ecfg.origins() for k in ecfg.horizons}
    gates = torch.cat([keep.flatten() for _, keep in preds.values()])
    assert ((gates >= 0) & (gates <= 1)).all() and (gates < 1).any()


@pytest.mark.unit
def test_reference_scores_do_not_change_when_a_model_is_added(world, tmp_path):
    # Arrange
    ck = _untrained_checkpoint(world, tmp_path / "best.pt")
    assert gat_eval.main(_args(world, tmp_path / "alone")) == 0
    # Act
    assert gat_eval.main(_args(world, tmp_path / "with", "--checkpoint", str(ck))) == 0
    # Assert
    alone = pd.read_csv(tmp_path / "alone" / "frames.csv")
    with_model = pd.read_csv(tmp_path / "with" / "frames.csv")
    pd.testing.assert_frame_equal(alone, with_model[with_model.method != "model"].reset_index(drop=True))


@pytest.mark.unit
@pytest.mark.parametrize("payload", [{"step": 3}, [1, 2]])
def test_a_checkpoint_without_model_weights_is_refused(world, tmp_path, payload):
    # Arrange
    ck = tmp_path / "bad.pt"
    torch.save(payload, ck)
    # Act / Assert
    with pytest.raises(ValueError, match="model"):
        gat_eval.main(_args(world, tmp_path / "eval", "--checkpoint", str(ck)))
    assert not (tmp_path / "eval").exists()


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
