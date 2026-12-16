"""Entraînement du prévisionniste : run court, points de reprise, reprise exacte, phase de déroulé."""
import json

import pandas as pd
import pytest
import torch

import gat_train
from gat_world import SPLIT, build_world


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return build_world(tmp_path_factory.mktemp("monde"))


@pytest.fixture(autouse=True)
def _synthetic_lut(monkeypatch, synthetic_lut):
    monkeypatch.setattr(gat_train, "load_lut", lambda lut_dir, device: synthetic_lut[None, None].to(device))


def _args(root, out, *extra):
    return ["--targets", str(root / "targets"), "--nodes", str(root / "nodes"), "--tracker", str(root / "track"),
            "--out", str(out), "--device", "cpu", "--train-split", SPLIT, "--val-split", SPLIT, "--no-exclusion",
            "--length", "8", "--burn-in", "2", "--horizon", "3", "--origin-stride", "2", "--batch", "2",
            "--d-model", "16", "--src-hidden", "8", "--heads", "2", "--max-steps", "3", "--val-every", "2",
            "--ckpt-every", "1", "--val-windows", "2", "--prefetch", "0", *extra]


@pytest.mark.unit
def test_short_run_writes_checkpoints_logs_and_best(world, tmp_path):
    # Arrange
    out = tmp_path / "run"
    # Act
    assert gat_train.main(_args(world, out)) == 0
    # Assert
    for name in ("last.pt", "best.pt", "run_config.json", "latent_stats.npz", "train.csv", "val.csv"):
        assert (out / name).is_file(), name
    train = pd.read_csv(out / "train.csv")
    assert train.step.tolist() == [1, 2, 3] and train.loss.notna().all() and (train.peak_mem_mb == 0).all()
    assert (train.reserved_mb == 0).all() and (train.rss_mb > 0).all()  # sur CPU : rien de réservé côté CUDA
    timing = train[["wait_s", "forward_s", "backward_s"]]
    assert (timing >= 0).all().all() and (train.forward_s > 0).all()
    val = pd.read_csv(out / "val.csv")
    assert val.step.tolist() == [2, 3]
    assert {"nrmse_k1", "nrmse_k3", "score_k3", "mass_k3", "csi1_k3", "csi10_k3"} <= set(val.columns)
    assert "mass_k1" in train.columns
    best = torch.load(out / "best.pt", weights_only=False)
    assert best["best_val"] == pytest.approx(val.score_k3.min()) and best["latent_dims"] is not None
    assert json.loads((out / "run_config.json").read_text())["mass_weight"] == gat_train.DEFAULT_MASS_WEIGHT


@pytest.mark.unit
def test_resume_continues_the_step_count_and_refuses_a_changed_model(world, tmp_path):
    # Arrange
    out = tmp_path / "run"
    assert gat_train.main(_args(world, out)) == 0
    # Act
    assert gat_train.main(_args(world, out, "--max-steps", "5", "--resume")) == 0
    # Assert
    assert pd.read_csv(out / "train.csv").step.tolist() == [1, 2, 3, 4, 5]
    with pytest.raises(ValueError):
        gat_train.main(_args(world, out, "--max-steps", "6", "--resume", "--d-model", "32"))


@pytest.mark.unit
def test_resuming_a_log_written_before_new_columns_keeps_it_readable(world, tmp_path):
    # Arrange : train.csv d'une version précédente, sans les colonnes de mémoire
    out = tmp_path / "run"
    assert gat_train.main(_args(world, out, "--max-steps", "2")) == 0
    old = pd.read_csv(out / "train.csv").drop(columns=["rss_mb", "reserved_mb"])
    old.to_csv(out / "train.csv", index=False)
    # Act
    assert gat_train.main(_args(world, out, "--max-steps", "3", "--resume")) == 0
    # Assert : une seule largeur de ligne, anciennes lignes sans mesure de mémoire
    train = pd.read_csv(out / "train.csv")
    assert train.step.tolist() == [1, 2, 3]
    assert train.rss_mb.isna().tolist() == [True, True, False]


@pytest.mark.unit
def test_existing_output_is_refused_without_resume_or_overwrite(world, tmp_path):
    out = tmp_path / "run"
    assert gat_train.main(_args(world, out, "--max-steps", "1")) == 0
    with pytest.raises(FileExistsError):
        gat_train.main(_args(world, out, "--max-steps", "1"))
    assert gat_train.main(_args(world, out, "--max-steps", "1", "--overwrite")) == 0


@pytest.mark.unit
def test_rollout_phase_starts_from_the_weights_of_a_previous_run(world, tmp_path):
    # Arrange
    first = tmp_path / "phase_a"
    assert gat_train.main(_args(world, first)) == 0
    weights = torch.load(first / "best.pt", weights_only=False)["model"]
    # Act
    second = tmp_path / "phase_b"
    assert gat_train.main(_args(world, second, "--rollout", "--init-from", str(first / "best.pt"),
                                "--max-steps", "1", "--lr", "1e-12")) == 0
    # Assert
    config = json.loads((second / "run_config.json").read_text())
    assert config["rollout"] is True and config["init_from"].endswith("best.pt")
    after = torch.load(second / "last.pt", weights_only=False)["model"]
    assert all(torch.allclose(after[k], weights[k], atol=1e-6) for k in weights)
    assert pd.read_csv(second / "train.csv").nrmse_k3.notna().all()


@pytest.mark.unit
def test_resume_with_more_steps_stretches_the_cosine_schedule(world, tmp_path):
    # Arrange
    out = tmp_path / "run"
    assert gat_train.main(_args(world, out)) == 0
    # Act
    assert gat_train.main(_args(world, out, "--max-steps", "5", "--resume")) == 0
    # Assert : le taux du pas s (avant sched.step) vaut lr × f((s − 1) / 5) sur tout le run repris
    lr = pd.read_csv(out / "train.csv").set_index("step").lr
    for step in (4, 5):
        assert lr[step] == pytest.approx(3e-4 * gat_train.cosine_factor(step - 1, 5), rel=1e-6)
    assert lr[5] < lr[4]


@pytest.mark.unit
def test_init_from_weights_with_other_latent_statistics_is_refused(world, tmp_path):
    # Arrange
    first = tmp_path / "phase_a"
    assert gat_train.main(_args(world, first, "--max-steps", "2")) == 0
    ck = torch.load(first / "best.pt", weights_only=False)
    ck["latent_mean"] = ck["latent_mean"] + 1.0
    torch.save(ck, tmp_path / "other.pt")
    # Act / Assert
    with pytest.raises(ValueError):
        gat_train.main(_args(world, tmp_path / "phase_b", "--rollout", "--init-from", str(tmp_path / "other.pt")))


@pytest.mark.unit
def test_resuming_a_run_from_before_the_mass_penalty_names_the_fix(world, tmp_path):
    # Arrange : run_config.json d'une version sans pénalité de masse
    out = tmp_path / "run"
    assert gat_train.main(_args(world, out, "--max-steps", "2")) == 0
    config = json.loads((out / "run_config.json").read_text())
    del config["mass_weight"]
    (out / "run_config.json").write_text(json.dumps(config))
    # Act / Assert
    with pytest.raises(ValueError, match="--mass-weight 0"):
        gat_train.main(_args(world, out, "--max-steps", "3", "--resume"))
    assert gat_train.main(_args(world, out, "--max-steps", "3", "--resume", "--mass-weight", "0")) == 0


@pytest.mark.unit
def test_short_sandwich_run_saves_both_lstms_and_its_order(world, tmp_path):
    # Arrange
    out = tmp_path / "run"
    # Act
    assert gat_train.main(_args(world, out, "--gat-order", "sandwich")) == 0
    # Assert
    best = torch.load(out / "best.pt", weights_only=False)
    assert best["model_cfg"]["gat_order"] == "sandwich"
    assert any(k.startswith("lstm2.") for k in best["model"])
    assert pd.read_csv(out / "train.csv").loss.notna().all()


@pytest.mark.unit
def test_init_from_weights_of_another_gat_order_is_refused_with_both_orders_named(world, tmp_path):
    # Arrange
    first = tmp_path / "after_a"
    assert gat_train.main(_args(world, first, "--max-steps", "1")) == 0
    # Act / Assert
    with pytest.raises(ValueError, match="after.*sandwich"):
        gat_train.main(_args(world, tmp_path / "sandwich_b", "--rollout", "--gat-order", "sandwich",
                             "--init-from", str(first / "best.pt")))


@pytest.mark.unit
def test_no_position_run_saves_a_position_free_model(world, tmp_path):
    # Arrange
    out = tmp_path / "run"
    # Act
    assert gat_train.main(_args(world, out, "--no-position")) == 0
    # Assert
    best = torch.load(out / "best.pt", weights_only=False)
    assert best["model_cfg"]["use_position"] is False
    assert json.loads((out / "run_config.json").read_text())["no_position"] is True


@pytest.mark.unit
def test_resuming_a_run_from_before_the_position_option_keeps_the_position(world, tmp_path):
    # Arrange : run_config.json d'une version sans l'option
    out = tmp_path / "run"
    assert gat_train.main(_args(world, out, "--max-steps", "2")) == 0
    config = json.loads((out / "run_config.json").read_text())
    del config["no_position"]
    (out / "run_config.json").write_text(json.dumps(config))
    # Act / Assert : reprise acceptée avec la position, refusée sans (en nommant l'option)
    with pytest.raises(ValueError, match="--no-position"):
        gat_train.main(_args(world, out, "--max-steps", "3", "--resume", "--no-position"))
    assert gat_train.main(_args(world, out, "--max-steps", "3", "--resume")) == 0
    assert json.loads((out / "run_config.json").read_text())["no_position"] is False


@pytest.mark.unit
def test_init_from_weights_with_another_position_setting_is_refused(world, tmp_path):
    # Arrange
    first = tmp_path / "a"
    assert gat_train.main(_args(world, first, "--max-steps", "1")) == 0
    # Act / Assert
    with pytest.raises(ValueError, match="position"):
        gat_train.main(_args(world, tmp_path / "b", "--rollout", "--no-position", "--init-from",
                             str(first / "best.pt")))


@pytest.mark.unit
def test_resuming_a_run_from_before_both_options_names_every_fix_at_once(world, tmp_path):
    # Arrange
    out = tmp_path / "run"
    assert gat_train.main(_args(world, out, "--max-steps", "2")) == 0
    config = json.loads((out / "run_config.json").read_text())
    for key in ("mass_weight", "no_position"):
        del config[key]
    (out / "run_config.json").write_text(json.dumps(config))
    # Act / Assert
    with pytest.raises(ValueError, match="--mass-weight 0.*--no-position"):
        gat_train.main(_args(world, out, "--max-steps", "3", "--resume", "--no-position"))
    assert gat_train.main(_args(world, out, "--max-steps", "3", "--resume", "--mass-weight", "0")) == 0
    saved = json.loads((out / "run_config.json").read_text())
    assert saved["mass_weight"] == 0.0 and saved["no_position"] is False


@pytest.mark.unit
def test_init_from_weights_saved_before_the_position_option_counts_as_with_position(world, tmp_path):
    # Arrange
    first = tmp_path / "a"
    assert gat_train.main(_args(world, first, "--max-steps", "1")) == 0
    ck = torch.load(first / "best.pt", weights_only=False)
    del ck["model_cfg"]["use_position"]
    torch.save(ck, tmp_path / "old.pt")
    # Act / Assert
    assert gat_train.main(_args(world, tmp_path / "b", "--rollout", "--init-from", str(tmp_path / "old.pt"))) == 0
    with pytest.raises(ValueError, match="position"):
        gat_train.main(_args(world, tmp_path / "c", "--rollout", "--no-position", "--init-from",
                             str(tmp_path / "old.pt")))
