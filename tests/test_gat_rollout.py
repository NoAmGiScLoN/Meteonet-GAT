"""Passage d'une fenêtre dans le prévisionniste : pertes à un pas et en déroulé, comparées à l'advection."""
import dataclasses

import numpy as np
import pytest
import torch

from gat_baselines import predictions
from gat_batch import collate, with_motion
from gat_data import TrainWindowConfig, latent_stats, load_sample, train_windows
from gat_model import Forecaster, ModelConfig
from gat_rollout import window_losses
from gat_world import SPLIT, build_world
from image_loss import frame_loss, pack_sources, render_frames
from target_frames import TargetSource
from window_data import NodeSource

CPU = torch.device("cpu")
WCFG = TrainWindowConfig(length=8, burn_in=2, horizon=3, origin_stride=2)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return build_world(tmp_path_factory.mktemp("monde"))


@pytest.fixture(scope="module")
def setup(world):
    dims, stats = latent_stats(world / "nodes", keep_day=lambda day: True)
    nodes, targets = NodeSource(world / "nodes", world / "track", dims), TargetSource(world / "targets")
    starts = train_windows(world / "targets", SPLIT, WCFG, frozenset()).start
    samples = [load_sample(nodes, targets, s, WCFG) for s in starts]
    cfg = ModelConfig(latent_dim=len(dims), d_model=16, src_hidden=8, heads=2, radius_px=40.0)
    return samples, stats, cfg


def _advection_loss(sample, j, k, lut5):
    target = sample.targets[(j, k)]
    keep = np.ones(len(sample.frames[j + k].track_id), dtype=bool)  # non utilisé par l'advection
    pred = predictions(sample.frames, j, k, keep)["advection"]
    rec = render_frames(*pack_sources([pred], CPU), target.rate.shape, lut5)
    return float(frame_loss(rec, torch.as_tensor(target.rate)[None], torch.as_tensor(target.valid)[None])[0])


@pytest.mark.unit
def test_untrained_model_scores_exactly_like_advection_at_every_step(setup, synthetic_lut):
    # Arrange
    samples, stats, cfg = setup
    lut5 = synthetic_lut[None, None]
    torch.manual_seed(0)
    model = Forecaster(cfg).eval()
    # Act
    with torch.no_grad():
        result = window_losses(model, samples, WCFG, stats, lut5, CPU, rollout=True)
    # Assert
    assert {(r.window, r.origin, r.horizon) for r in result.records} == {
        (w, j, k) for w in range(len(samples)) for (j, k) in samples[w].targets}
    for r in result.records:
        want = _advection_loss(samples[r.window], r.origin, r.horizon, lut5)
        assert r.loss == pytest.approx(want, rel=1e-4, abs=1e-6) or (np.isnan(r.loss) and np.isnan(want))


@pytest.mark.unit
def test_teacher_forcing_alone_scores_only_one_step_targets(setup, synthetic_lut):
    # Arrange
    samples, stats, cfg = setup
    # Act
    with torch.no_grad():
        result = window_losses(Forecaster(cfg), samples, WCFG, stats, synthetic_lut[None, None], CPU, rollout=False)
    # Assert
    assert {r.horizon for r in result.records} == {1}
    finite = [r.loss for r in result.records if np.isfinite(r.loss)]
    assert result.n_frames == len(finite) and result.loss.item() == pytest.approx(np.mean(finite), rel=1e-5)


@pytest.mark.unit
def test_rollout_loss_reaches_every_parameter(setup, synthetic_lut):
    # Arrange
    samples, stats, cfg = setup
    torch.manual_seed(0)
    model = Forecaster(dataclasses.replace(cfg, checkpoint_gat=False))
    for p in model.parameters():
        if not p.abs().sum():
            torch.nn.init.normal_(p, std=0.05)
    # Act
    result = window_losses(model, samples, WCFG, stats, synthetic_lut[None, None], CPU, rollout=True)
    result.loss.backward()
    # Assert
    missing = [n for n, p in model.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()
               or not p.grad.abs().sum()]
    assert missing == []


@pytest.mark.unit
def test_with_motion_moves_the_center_and_sets_the_velocity_to_the_displacement(setup):
    # Arrange
    samples, stats, _ = setup
    batch = collate([samples[0].frames[3]], stats, CPU)
    moved = batch.sources.clone()
    moved[..., :2] += torch.tensor([3.0, -2.0])
    keep = batch.src_mask.float()
    # Act
    nxt = with_motion(batch, moved, keep)
    # Assert
    real = batch.node_mask[0]
    assert torch.allclose(nxt.velocity[0, real], torch.tensor([3.0, -2.0]).expand(int(real.sum()), 2), atol=1e-5)
    assert torch.allclose(nxt.center - batch.center, nxt.velocity, atol=1e-5)
    assert torch.equal(nxt.latent, batch.latent) and torch.equal(nxt.sources, moved)


@pytest.mark.unit
def test_with_motion_keeps_the_velocity_when_the_weights_are_negligible(setup):
    # Arrange : amplitudes très négatives (softplus ~ 1e-20) et portes nulles
    samples, stats, _ = setup
    batch = collate([samples[0].frames[3]], stats, CPU)
    moved = batch.sources.clone()
    moved[..., :2] += 50.0
    moved[..., 2] = -45.0
    # Act
    nxt = with_motion(batch, moved, torch.full_like(batch.src_mask, 1e-6, dtype=torch.float32))
    # Assert
    assert torch.isfinite(nxt.velocity).all() and torch.equal(nxt.velocity, batch.velocity)
