"""Rendu de cartes entières et perte en espace image du prévisionniste."""
import numpy as np
import pytest
import torch

import variable_source_fit as vsf
from image_loss import MASS_EPS, cell_scores, frame_loss, frame_scores, mass_penalty, pack_sources, render_frames

HW = (40, 50)


def _sources(x: float, y: float, amp: float = 2.0) -> np.ndarray:
    return np.array([[x, y, amp, 1.5, 1.0, 0.3, 0.0, 0.2]], dtype=np.float32)


@pytest.mark.unit
def test_frame_render_matches_crop_render_shifted(synthetic_lut):
    lut5 = synthetic_lut[None, None]
    src = _sources(30.0, 20.0)
    params, active = pack_sources([src], torch.device("cpu"))
    frame = render_frames(params, active, HW, lut5)[0]
    local = torch.tensor(src)
    local[:, 0] -= 20
    local[:, 1] -= 10
    crop = vsf.render_windowed(local[None], torch.ones(1, 1), 20, 20, "diffusion", lut5)[0]
    assert torch.allclose(frame[10:30, 20:40], crop, atol=1e-6)


@pytest.mark.unit
def test_pack_pads_with_inactive_slots_that_render_nothing(synthetic_lut):
    lut5 = synthetic_lut[None, None]
    a, b = _sources(10, 10), np.concatenate([_sources(30, 20), _sources(35, 25)])
    params, active = pack_sources([a, b, np.zeros((0, 8), np.float32)], torch.device("cpu"))
    assert params.shape == (3, 2, 8) and active.tolist() == [[1, 0], [1, 1], [0, 0]]
    rec = render_frames(params, active, HW, lut5)
    alone = render_frames(*pack_sources([a], torch.device("cpu")), HW, lut5)
    assert torch.allclose(rec[0], alone[0]) and not rec[2].any()


@pytest.mark.unit
def test_loss_is_zero_for_a_perfect_additive_prediction_and_ignores_invalid_pixels(synthetic_lut):
    lut5 = synthetic_lut[None, None]
    parents = np.concatenate([_sources(20, 20), _sources(26, 20)])  # deux cellules qui fusionnent
    rec = render_frames(*pack_sources([parents], torch.device("cpu")), HW, lut5)
    target = rec.detach().clone()
    valid = torch.ones_like(target, dtype=torch.bool)
    assert frame_loss(rec, target, valid)[0].item() == pytest.approx(0.0, abs=1e-12)
    noisy = target.clone()
    noisy[0, :5] = 50.0
    valid[0, :5] = False
    assert frame_loss(rec, noisy, valid)[0].item() == pytest.approx(0.0, abs=1e-12)


@pytest.mark.unit
def test_loss_penalises_rain_where_a_cell_died_and_has_gradient(synthetic_lut):
    lut5 = synthetic_lut[None, None]
    params, active = pack_sources([_sources(20, 20)], torch.device("cpu"))
    params.requires_grad_(True)
    rec = render_frames(params, active, HW, lut5)
    target = torch.zeros_like(rec)
    target[0, 0, 0] = 1.0  # un pixel de pluie ailleurs : dénominateur non nul
    loss = frame_loss(rec, target, torch.ones_like(rec, dtype=torch.bool))
    assert loss.item() > 1.0
    loss.sum().backward()
    assert params.grad[0, 0, 2] > 0  # baisser l'amplitude réduit la perte


@pytest.mark.unit
def test_frame_without_target_rain_has_nan_loss():
    rec = torch.zeros(1, *HW)
    loss = frame_loss(rec, torch.zeros_like(rec), torch.ones_like(rec, dtype=torch.bool))
    assert torch.isnan(loss[0])


@pytest.mark.unit
def test_scores_match_fitter_metrics_and_csi():
    rng = np.random.default_rng(0)
    target = torch.tensor(rng.uniform(0, 5, (1, *HW)), dtype=torch.float32)
    rec = target * 0.9
    valid = torch.ones_like(target, dtype=torch.bool)
    s = frame_scores(rec, target, valid, thresholds=(1.0,))
    want = vsf.metrics(rec, target, valid)[0]["nrmse"]
    assert s[0]["nrmse"] == pytest.approx(want, rel=1e-5)
    hits = ((rec >= 1) & (target >= 1)).sum().item()
    union = ((rec >= 1) | (target >= 1)).sum().item()
    assert s[0]["csi_1"] == pytest.approx(hits / union)
    assert s[0]["target_mass"] == pytest.approx(float(target.sum()), rel=1e-5)
    assert s[0]["pred_mass"] == pytest.approx(float(rec.sum()), rel=1e-5)


@pytest.mark.unit
def test_scores_report_false_alarm_mass_when_no_rain_is_observed():
    rec = torch.zeros(1, *HW)
    rec[0, 3, 3] = 2.5
    s = frame_scores(rec, torch.zeros_like(rec), torch.ones_like(rec, dtype=torch.bool))[0]
    assert np.isnan(s["nrmse"]) and s["target_mass"] == 0 and s["pred_mass"] == pytest.approx(2.5)


@pytest.mark.unit
def test_cell_scores_use_the_cell_window_and_ignore_other_cells():
    target = torch.zeros(*HW)
    target[5:10, 5:10] = 2.0
    target[5:10, 12:15] = 3.0  # une autre cellule dans la fenêtre
    rec = target.clone()
    rec[5:10, 12:15] = 0.0  # mal prédite, mais pas notre cellule
    cell = torch.zeros(*HW, dtype=torch.bool)
    cell[5:10, 5:10] = True
    other = torch.zeros(*HW, dtype=torch.bool)
    other[5:10, 12:15] = True
    valid = torch.ones(*HW, dtype=torch.bool)
    nrmse = cell_scores(rec.numpy(), target.numpy(), (valid & ~other).numpy(), [(3, 3, cell[3:17, 3:17].numpy())])
    assert nrmse == [pytest.approx(0.0)]


@pytest.mark.unit
def test_mass_penalty_is_zero_for_the_right_mass_and_log_squared_otherwise():
    target = torch.zeros(2, *HW)
    target[:, 5:15, 5:15] = 4.0  # masse 400
    valid = torch.ones_like(target, dtype=torch.bool)
    rec = target.clone()
    rec[1] *= 0.5  # cellule effacée de moitié, même forme
    penalty = mass_penalty(rec, target, valid)
    want = np.log((200.0 + MASS_EPS) / (400.0 + MASS_EPS)) ** 2
    assert penalty[0].item() == pytest.approx(0.0, abs=1e-12) and penalty[1].item() == pytest.approx(want, rel=1e-5)


@pytest.mark.unit
def test_mass_penalty_ignores_invalid_pixels_and_is_nan_without_target_rain():
    target = torch.zeros(2, *HW)
    target[0, 5:15, 5:15] = 4.0
    rec = target.clone()
    rec[:, 30:, 30:] = 9.0  # pluie prédite sur des pixels écartés (naissances, hors cellules suivies)
    valid = torch.ones_like(target, dtype=torch.bool)
    valid[:, 30:, 30:] = False
    penalty = mass_penalty(rec, target, valid)
    assert penalty[0].item() == pytest.approx(0.0, abs=1e-12) and torch.isnan(penalty[1])


@pytest.mark.unit
def test_mass_penalty_pushes_a_faded_prediction_back_up(synthetic_lut):
    lut5 = synthetic_lut[None, None]
    params, active = pack_sources([_sources(20, 20)], torch.device("cpu"))
    target = render_frames(params, active, HW, lut5).detach()
    faded = params.clone()
    faded[0, 0, 2] -= 1.0  # amplitude (pré-activation) plus faible : moins de masse
    faded.requires_grad_(True)
    penalty = mass_penalty(render_frames(faded, active, HW, lut5), target, torch.ones_like(target, dtype=torch.bool))
    penalty.sum().backward()
    assert penalty.item() > 0 and faded.grad[0, 0, 2] < 0  # monter l'amplitude réduit la pénalité
