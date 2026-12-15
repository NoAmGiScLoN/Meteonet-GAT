"""Passage d'une fenêtre dans le prévisionniste : pertes à un pas et en déroulé, comparées à l'advection."""
import dataclasses

import numpy as np
import pytest
import torch

from gat_baselines import predictions
from gat_batch import collate, with_motion
from gat_data import TrainWindowConfig, latent_stats, load_sample, train_windows
from gat_model import Forecaster, ModelConfig
from gat_rollout import _Scorer, _stepper, render_step, run_window, window_losses
from gat_world import SPLIT, build_world
from image_loss import frame_loss, frame_scores, mass_penalty, pack_sources, render_frames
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


def _rainy_key(samples):
    return next(key for key in sorted(samples[0].targets) if key[1] == 1
                and all((s.targets[key].rate[s.targets[key].valid] > 0).any() for s in samples))


def _scored_sources(samples, stats, key):
    batch = collate([s.frames[key[0]] for s in samples], stats, CPU)
    return batch.sources.clone().requires_grad_(), batch.src_mask.float()


def _saved_bytes(fn) -> int:
    """Octets gardés pour la passe arrière par le graphe pendant fn() (hors régions recalculées) ; un tenseur gardé
    par plusieurs opérations (même stockage) n'est compté qu'une fois."""
    seen: dict[tuple[int, int], int] = {}

    def pack(t):
        seen[(t.untyped_storage().data_ptr(), t.storage_offset())] = t.numel() * t.element_size()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        fn()
    return sum(seen.values())


@pytest.mark.unit
def test_checkpointed_rendering_gives_the_same_loss_and_gradient(setup, synthetic_lut):
    # Arrange
    samples, stats, _ = setup
    lut5, key = synthetic_lut[None, None], _rainy_key(samples)
    sources, keep = _scored_sources(samples, stats, key)
    rate = torch.as_tensor(np.stack([s.targets[key].rate for s in samples]))
    valid = torch.as_tensor(np.stack([s.targets[key].valid for s in samples]))
    plain = frame_loss(render_step(sources, keep, rate.shape[1:], lut5), rate, valid).mean()
    (want,) = torch.autograd.grad(plain, sources)
    scorer = _Scorer(samples, lut5, CPU)
    # Act
    scorer.add(sources, keep, *key)
    loss = scorer.result().loss
    (got,) = torch.autograd.grad(loss, sources)
    # Assert
    assert loss.item() == pytest.approx(plain.item(), rel=1e-6)
    assert torch.allclose(got, want, rtol=1e-5, atol=1e-8)


@pytest.mark.unit
def test_rendering_keeps_only_its_inputs_and_output_for_backward(setup, synthetic_lut):
    # Arrange : sans recalcul, le rendu garde ~15 tenseurs de la taille de chaque fenêtre de source
    samples, stats, _ = setup
    lut5, key = synthetic_lut[None, None], _rainy_key(samples)
    sources, keep = _scored_sources(samples, stats, key)
    hw = samples[0].targets[key].rate.shape
    rate = torch.as_tensor(np.stack([s.targets[key].rate for s in samples]))
    valid = torch.as_tensor(np.stack([s.targets[key].valid for s in samples]))
    plain = _saved_bytes(lambda: render_step(sources, keep, hw, lut5))
    rendered = render_step(sources, keep, hw, lut5).detach().requires_grad_()
    loss_only = _saved_bytes(lambda: frame_loss(rendered, rate, valid))
    inputs = sum(t.numel() * t.element_size() for t in (sources, keep, lut5))
    # Act
    scored = _saved_bytes(lambda: _Scorer(samples, lut5, CPU).add(sources, keep, *key))
    # Assert : seulement ce que garde la perte et les entrées du rendu, bien moins que le rendu direct
    small = 1024  # vecteurs par carte (masque des pertes finies)
    assert scored < plain / 4 and scored <= loss_only + inputs + small


def _window_loss(model, samples, stats, recompute):
    kept = []
    run_window(model, [s.frames for s in samples], WCFG, stats, CPU, lambda s, k, o, h: kept.append((s, k)),
               rollout=True, recompute=recompute)
    return sum((s * k[..., None]).sum() for s, k in kept)


def _active_model(cfg):
    torch.manual_seed(0)
    model = Forecaster(cfg).train()
    with torch.no_grad():
        for p in model.parameters():
            if not p.abs().sum():
                p.normal_(std=0.05)
    return model


@pytest.mark.unit
@pytest.mark.parametrize("order", ["after", "sandwich"])
def test_recomputed_model_steps_give_the_same_gradients(setup, order):
    # Arrange
    samples, stats, cfg = setup
    model = _active_model(dataclasses.replace(cfg, gat_order=order))
    # Act
    grads = []
    for recompute in (False, True):
        model.zero_grad(set_to_none=True)
        _window_loss(model, samples, stats, recompute).backward()
        grads.append([p.grad.clone() for p in model.parameters()])
    # Assert
    for plain, recomputed in zip(*grads):
        assert torch.allclose(plain, recomputed, rtol=1e-5, atol=1e-7)


@pytest.mark.unit
def test_recomputed_model_steps_keep_far_less_for_backward(setup):
    # Arrange
    samples, stats, cfg = setup
    model = _active_model(cfg)
    # Act
    plain = _saved_bytes(lambda: _window_loss(model, samples, stats, recompute=False))
    recomputed = _saved_bytes(lambda: _window_loss(model, samples, stats, recompute=True))
    # Assert
    assert recomputed < plain / 4


@pytest.mark.unit
def test_model_steps_run_directly_without_gradients(setup):
    # Arrange : validation et évaluation tournent sous no_grad
    _, _, cfg = setup
    model = Forecaster(cfg)
    # Act / Assert
    with torch.no_grad():
        assert _stepper(model, recompute=True) == model.step
    assert _stepper(model, recompute=False) == model.step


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


@pytest.mark.unit
def test_mass_weight_adds_the_mass_penalty_to_each_frame_term(setup, synthetic_lut):
    # Arrange
    samples, stats, _ = setup
    lut5, key = synthetic_lut[None, None], _rainy_key(samples)
    sources, keep = _scored_sources(samples, stats, key)
    with torch.no_grad():
        sources[..., 2] -= 0.5  # prédiction atténuée : pénalité non nulle
    rate = torch.as_tensor(np.stack([s.targets[key].rate for s in samples]))
    valid = torch.as_tensor(np.stack([s.targets[key].valid for s in samples]))
    rec = render_step(sources, keep, rate.shape[1:], lut5)
    nrmse2, penalty = frame_loss(rec, rate, valid), mass_penalty(rec, rate, valid)
    plain, weighted = _Scorer(samples, lut5, CPU), _Scorer(samples, lut5, CPU, mass_weight=2.0)
    # Act
    plain.add(sources, keep, *key)
    weighted.add(sources, keep, *key)
    # Assert : la NRMSE notée ne change pas, l'objectif reçoit 2 × la pénalité
    assert penalty.min().item() > 0
    assert weighted.result().loss.item() == pytest.approx((nrmse2 + 2.0 * penalty).mean().item(), rel=1e-5)
    assert plain.result().loss.item() == pytest.approx(nrmse2.mean().item(), rel=1e-5)
    assert len(weighted.result().records) == len(samples)
    for r, l2, p in zip(weighted.result().records, nrmse2.tolist(), penalty.tolist()):
        assert r.loss == pytest.approx(l2, rel=1e-5) and r.objective == pytest.approx(l2 + 2.0 * p, rel=1e-5)


@pytest.mark.unit
def test_records_carry_mass_ratio_and_csi_of_each_frame(setup, synthetic_lut):
    # Arrange
    samples, stats, _ = setup
    lut5, key = synthetic_lut[None, None], _rainy_key(samples)
    sources, keep = _scored_sources(samples, stats, key)
    rate = torch.as_tensor(np.stack([s.targets[key].rate for s in samples]))
    valid = torch.as_tensor(np.stack([s.targets[key].valid for s in samples]))
    want = frame_scores(render_step(sources, keep, rate.shape[1:], lut5).detach(), rate, valid)
    scorer = _Scorer(samples, lut5, CPU)
    # Act
    with torch.no_grad():
        scorer.add(sources, keep, *key)
    # Assert
    assert len(scorer.result().records) == len(want)
    for r, s in zip(scorer.result().records, want):
        assert r.mass_ratio == pytest.approx(s["pred_mass"] / s["target_mass"], rel=1e-5)
        assert r.csi_1 == pytest.approx(s["csi_1"], nan_ok=True)
        assert r.csi_10 == pytest.approx(s["csi_10"], nan_ok=True)


@pytest.mark.unit
def test_mass_penalty_keeps_almost_nothing_more_for_backward(setup, synthetic_lut):
    # Arrange : le Jetson partage 8 Go ; la pénalité ne doit pas garder de carte flottante en plus par carte notée
    samples, stats, _ = setup
    lut5, key = synthetic_lut[None, None], _rainy_key(samples)
    sources, keep = _scored_sources(samples, stats, key)
    frame_bytes = int(np.prod(samples[0].targets[key].rate.shape)) * len(samples)  # une carte booléenne du lot
    # Act
    plain = _saved_bytes(lambda: _Scorer(samples, lut5, CPU).add(sources, keep, *key))
    weighted = _saved_bytes(lambda: _Scorer(samples, lut5, CPU, mass_weight=1.0).add(sources, keep, *key))
    # Assert
    assert weighted <= plain + frame_bytes + 1024


@pytest.mark.unit
def test_mass_weight_changes_the_gradient_and_keeps_it_finite(setup, synthetic_lut):
    # Arrange
    samples, stats, cfg = setup
    model = _active_model(dataclasses.replace(cfg, checkpoint_gat=False))
    grads = []
    # Act
    for weight in (0.0, 1.0):
        model.zero_grad(set_to_none=True)
        window_losses(model, samples, WCFG, stats, synthetic_lut[None, None], CPU, True, weight).loss.backward()
        grads.append(torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None]))
    # Assert
    assert torch.isfinite(grads[1]).all() and not torch.allclose(grads[0], grads[1])


@pytest.mark.unit
def test_untrained_sandwich_scores_exactly_like_advection_in_rollout(setup, synthetic_lut):
    # Arrange
    samples, stats, cfg = setup
    lut5 = synthetic_lut[None, None]
    sandwich = Forecaster(dataclasses.replace(cfg, gat_order="sandwich"))
    # Act
    with torch.no_grad():
        got = window_losses(sandwich, samples, WCFG, stats, lut5, CPU, rollout=True).records
        want = window_losses(Forecaster(cfg), samples, WCFG, stats, lut5, CPU, rollout=True).records
    # Assert
    assert len(got) == len(want) > 0
    for a, b in zip(got, want):
        assert (a.origin, a.horizon) == (b.origin, b.horizon)
        assert a.loss == pytest.approx(b.loss, rel=1e-5, abs=1e-7) or (np.isnan(a.loss) and np.isnan(b.loss))
