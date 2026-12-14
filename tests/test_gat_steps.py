"""Pas d'optimisation du prévisionniste : lots sans pluie, pics de gradient, arrêt sur pas écartés en série."""
import collections
import dataclasses

import numpy as np
import pytest
import torch

from gat_data import TrainWindowConfig, latent_stats, load_sample, train_windows
from gat_model import Forecaster, ModelConfig
from gat_rollout import FrameRecord
from gat_steps import MAX_CONSECUTIVE_SKIPS, Guard, StepSettings, frame_summary, train_step, validate
from gat_world import SPLIT, build_world
from target_frames import TargetSource
from train_guard import SkipCounter, Snapshot
from window_data import NodeSource

CPU = torch.device("cpu")
WCFG = TrainWindowConfig(length=8, burn_in=2, horizon=3, origin_stride=2)
SETTINGS = StepSettings(clip=1.0, spike_factor=10.0, rollout=False)


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    world = build_world(tmp_path_factory.mktemp("monde"))
    dims, stats = latent_stats(world / "nodes", keep_day=lambda day: True)
    nodes, targets = NodeSource(world / "nodes", world / "track", dims), TargetSource(world / "targets")
    start = train_windows(world / "targets", SPLIT, WCFG, frozenset()).start.iloc[0]
    sample = load_sample(nodes, targets, start, WCFG)
    cfg = ModelConfig(latent_dim=len(dims), d_model=16, src_hidden=8, heads=2, radius_px=40.0)
    return sample, stats, cfg


def _guard(norms=()):
    return Guard(norms=collections.deque(norms, maxlen=5), skips=SkipCounter(), snapshot=Snapshot())


def _dry(sample):
    dry = {key: dataclasses.replace(t, rate=np.zeros_like(t.rate)) for key, t in sample.targets.items()}
    return dataclasses.replace(sample, targets=dry)


@pytest.mark.unit
def test_dry_batch_is_logged_but_not_counted_as_a_skip(setup, synthetic_lut):
    # Arrange
    sample, stats, cfg = setup
    model, guard = Forecaster(cfg), _guard()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    # Act
    row = train_step(model, opt, [_dry(sample)], WCFG, stats, synthetic_lut[None, None], CPU, SETTINGS, guard, 1)
    # Assert
    assert row["skipped"] == "sans pluie" and row["n_frames"] == 0 and guard.skips.total == 0


@pytest.mark.unit
def test_gradient_spike_is_skipped_and_leaves_the_weights_unchanged(setup, synthetic_lut):
    # Arrange
    sample, stats, cfg = setup
    model, guard = Forecaster(cfg), _guard([1e-12] * 5)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    # Act
    row = train_step(model, opt, [sample], WCFG, stats, synthetic_lut[None, None], CPU, SETTINGS, guard, 1)
    # Assert
    assert row["skipped"] == "pic de gradient" and guard.skips.total == 1
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())


@pytest.mark.unit
def test_too_many_consecutive_skips_stop_the_run(setup, synthetic_lut):
    # Arrange
    sample, stats, cfg = setup
    model, guard = Forecaster(cfg), _guard([1e-12] * 5)
    guard.skips.consecutive = MAX_CONSECUTIVE_SKIPS - 1
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    # Act / Assert
    with pytest.raises(RuntimeError):
        train_step(model, opt, [sample], WCFG, stats, synthetic_lut[None, None], CPU, SETTINGS, guard, 1)


@pytest.mark.unit
def test_snapshot_is_ready_once_taken():
    snap = Snapshot()
    assert not snap.ready
    model = torch.nn.Linear(2, 2)
    snap.take(model, torch.optim.SGD(model.parameters(), lr=0.1))
    assert snap.ready


def _record(h, loss, objective, mass, csi1, csi10):
    return FrameRecord(window=0, origin=0, horizon=h, loss=loss, objective=objective, mass_ratio=mass, csi_1=csi1,
                       csi_10=csi10)


@pytest.mark.unit
def test_frame_summary_reports_nrmse_score_mass_and_csi_per_horizon():
    # Arrange : la carte sans pluie (NaN) est écartée
    nan = float("nan")
    records = [_record(1, 0.04, 0.05, 0.9, 0.6, 0.2), _record(1, 0.16, 0.25, 0.7, 0.4, nan),
               _record(3, 0.36, 0.64, 0.5, 0.2, 0.0), _record(3, nan, nan, nan, nan, nan)]
    # Act
    row = frame_summary(records, (1, 3))
    # Assert
    assert row["nrmse_k1"] == pytest.approx(0.3) and row["score_k1"] == pytest.approx((0.05 ** 0.5 + 0.5) / 2)
    assert row["mass_k1"] == pytest.approx(0.8) and row["csi1_k1"] == pytest.approx(0.5)
    assert row["csi10_k1"] == pytest.approx(0.2)
    assert row["nrmse_k3"] == pytest.approx(0.6) and row["score_k3"] == pytest.approx(0.8)
    assert row["mass_k3"] == pytest.approx(0.5) and row["csi10_k3"] == pytest.approx(0.0)


@pytest.mark.unit
def test_validation_without_mass_weight_scores_like_the_nrmse(setup, synthetic_lut):
    # Arrange
    sample, stats, cfg = setup
    # Act
    row = validate(Forecaster(cfg), [[sample]], WCFG, stats, synthetic_lut[None, None], CPU)
    # Assert
    assert row["score_k3"] == pytest.approx(row["nrmse_k3"]) and 0 < row["mass_k3"] < 2
    assert {"csi1_k1", "csi10_k1", "csi1_k3", "csi10_k3", "mass_k1"} <= set(row)


@pytest.mark.unit
def test_mass_weight_raises_the_validation_score_of_a_faded_model(setup, synthetic_lut):
    # Arrange : décodeur qui atténue toutes les sources (porte à moins de 1)
    sample, stats, cfg = setup
    torch.manual_seed(0)
    model = Forecaster(cfg)
    with torch.no_grad():
        for p in model.parameters():
            if not p.abs().sum():
                p.normal_(std=0.05)
    # Act
    plain = validate(model, [[sample]], WCFG, stats, synthetic_lut[None, None], CPU)
    weighted = validate(model, [[sample]], WCFG, stats, synthetic_lut[None, None], CPU, mass_weight=1.0)
    # Assert
    assert weighted["nrmse_k3"] == pytest.approx(plain["nrmse_k3"])
    assert weighted["mass_k3"] != pytest.approx(1.0, abs=1e-3) and weighted["score_k3"] > plain["score_k3"]


@pytest.mark.unit
def test_train_step_logs_the_mass_ratio(setup, synthetic_lut):
    # Arrange
    sample, stats, cfg = setup
    model, guard = Forecaster(cfg), _guard()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    settings = dataclasses.replace(SETTINGS, mass_weight=1.0)
    # Act
    row = train_step(model, opt, [sample], WCFG, stats, synthetic_lut[None, None], CPU, settings, guard, 1)
    # Assert
    assert row["skipped"] == "" and np.isfinite(row["mass_k1"]) and row["mass_k1"] > 0
