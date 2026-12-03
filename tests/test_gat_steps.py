"""Pas d'optimisation du prévisionniste : lots sans pluie, pics de gradient, arrêt sur pas écartés en série."""
import collections
import dataclasses

import numpy as np
import pytest
import torch

from gat_data import TrainWindowConfig, latent_stats, load_sample, train_windows
from gat_model import Forecaster, ModelConfig
from gat_steps import MAX_CONSECUTIVE_SKIPS, Guard, StepSettings, train_step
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
