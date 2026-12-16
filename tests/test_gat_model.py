"""Prévisionniste GAT-LSTM : plongement des nœuds, LSTM des pistes, GAT de la carte, décodeur résiduel."""
import dataclasses

import numpy as np
import pytest
import torch

from gat_batch import LatentStats, collate, with_motion
from gat_model import Forecaster, ModelConfig, advect, source_features
from gat_synth import LATENT_DIM, node_frame
from track_memory import TrackMemory

CPU = torch.device("cpu")
CFG = ModelConfig(latent_dim=LATENT_DIM, d_model=16, src_hidden=8, heads=2, radius_px=50.0)


def _batch(frames):
    return collate(frames, LatentStats.identity(LATENT_DIM), CPU)


def _step(model, frames):
    batch = _batch(frames)
    memory = TrackMemory.empty(len(frames), model.state_dim, CPU)
    links = [(f.link_child, f.link_parent, f.link_share) for f in frames]
    return model.step(batch, *memory.inherit(links, batch.node_mask.shape[1]))


def _randomise(model):
    """Sort les couches de sortie de leur initialisation nulle (pour tester le flux du gradient et le GAT)."""
    torch.manual_seed(1)
    for p in model.parameters():
        if not p.abs().sum():
            torch.nn.init.normal_(p, std=0.3)
    return model


def _frame():
    return node_frame([1, 2, 3], [(10, 10), (30, 12), (200, 200)], k=[3, 2, 4],
                      velocity=[(1.5, -0.5), (2.0, 0.0), (-1.0, 1.0)])


@pytest.mark.unit
def test_untrained_model_is_exactly_advection():
    # Arrange
    torch.manual_seed(0)
    model = Forecaster(CFG)
    frame = _frame()
    # Act
    out = _step(model, [frame])
    # Assert
    batch = _batch([frame])
    assert torch.equal(out.sources, advect(batch.sources, batch.velocity, batch.src_mask))
    assert torch.equal(out.keep, batch.src_mask.float())


@pytest.mark.unit
def test_advect_moves_real_positions_by_one_step_only():
    # Arrange
    batch = _batch([_frame()])
    # Act
    moved = advect(batch.sources, batch.velocity, batch.src_mask)
    # Assert
    shift = moved - batch.sources
    assert torch.allclose(shift[0, 0, :3, 0], torch.full((3,), 1.5))
    assert torch.allclose(shift[0, 0, :3, 1], torch.full((3,), -0.5))
    assert not shift[0, 0, 3:].any() and not shift[..., 2:].any()


@pytest.mark.unit
def test_keep_gate_has_a_gradient_at_initialisation():
    # Arrange
    torch.manual_seed(0)
    model = Forecaster(CFG)
    # Act
    out = _step(model, [_frame()])
    out.keep.sum().backward()
    # Assert
    assert model.decoder.gate.weight.grad.abs().sum() > 0


@pytest.mark.unit
@pytest.mark.parametrize("order", ["after", "before", "none", "sandwich"])
def test_gradient_reaches_every_parameter(order):
    # Arrange
    torch.manual_seed(0)
    model = _randomise(Forecaster(dataclasses.replace(CFG, gat_order=order)))
    frames = [_frame(), node_frame([7], [(50, 50)], k=[2], velocity=[(0.5, 0.5)])]
    # Act
    out = _step(model, frames)
    (out.sources[..., :6].square().sum() + out.keep.sum() + out.h.sum() + out.c.sum()).backward()
    # Assert
    missing = [n for n, p in model.named_parameters() if p.grad is None or not p.grad.abs().sum()]
    assert missing == []


@pytest.mark.unit
@pytest.mark.parametrize("order", ["after", "sandwich"])
def test_gat_is_permutation_equivariant_within_a_frame(order):
    # Arrange
    torch.manual_seed(0)
    model = _randomise(Forecaster(dataclasses.replace(CFG, gat_order=order))).eval()
    frame = _frame()
    order = [2, 0, 1]
    permuted = dataclasses.replace(frame, track_id=frame.track_id[order], latent=frame.latent[order],
                                   sources=frame.sources[order], n_src=frame.n_src[order],
                                   globals=frame.globals[order], rows=frame.rows[order])
    # Act
    a, b = _step(model, [frame]), _step(model, [permuted])
    # Assert
    assert torch.allclose(a.sources[0, order], b.sources[0], atol=1e-5)
    assert torch.allclose(a.keep[0, order], b.keep[0], atol=1e-6)


@pytest.mark.unit
@pytest.mark.parametrize("order", ["after", "sandwich"])
def test_padding_and_distant_nodes_do_not_change_a_node(order):
    # Arrange
    torch.manual_seed(0)
    model = _randomise(Forecaster(dataclasses.replace(CFG, gat_order=order))).eval()
    near = node_frame([1, 2], [(10, 10), (30, 12)], k=[3, 2], velocity=[(1.5, -0.5), (2.0, 0.0)])
    far = node_frame([1, 2, 3], [(10, 10), (30, 12), (300, 300)], k=[3, 2, 6],
                     velocity=[(1.5, -0.5), (2.0, 0.0), (5.0, 5.0)])
    bigger = node_frame([9, 8, 7, 6], [(5, 5)] * 4, k=[6] * 4)
    # Act : `near` seule, avec une cellule lointaine (> rayon), puis en lot avec une carte plus grande (remplissage)
    alone = _step(model, [near])
    with_far = _step(model, [far])
    padded = _step(model, [near, bigger])
    # Assert
    assert torch.allclose(alone.sources[0, :2, :3], with_far.sources[0, :2, :3], atol=1e-5)
    assert torch.allclose(alone.sources[0], padded.sources[0, :2, :3], atol=1e-5)
    assert not padded.keep[0, 2:].any() and not padded.keep[0, :, 3:].any()


@pytest.mark.unit
def test_neighbours_within_the_radius_change_a_node_unless_the_gat_is_off():
    # Arrange
    torch.manual_seed(0)
    model = _randomise(Forecaster(CFG)).eval()
    off = _randomise(Forecaster(dataclasses.replace(CFG, gat_order="none"))).eval()
    off.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith("gat.")}, strict=False)
    one = node_frame([1], [(10, 10)], k=[3], velocity=[(1.5, -0.5)])
    two = node_frame([1, 2], [(10, 10), (30, 12)], k=[3, 2], velocity=[(1.5, -0.5), (2.0, 0.0)])
    # Act / Assert
    assert not torch.allclose(_step(model, [one]).sources[0, 0], _step(model, [two]).sources[0, 0, :3])
    assert torch.allclose(_step(off, [one]).sources[0, 0], _step(off, [two]).sources[0, 0, :3], atol=1e-6)


@pytest.mark.unit
def test_inherited_state_blends_with_the_learned_initial_state():
    # Arrange
    torch.manual_seed(0)
    model = _randomise(Forecaster(CFG)).eval()
    batch = _batch([node_frame([1], [(10, 10)], k=[2])])
    parent = torch.randn(1, 1, CFG.d_model)
    # Act
    born = model.step(batch, torch.zeros_like(parent), torch.zeros_like(parent), torch.zeros(1, 1))
    child = model.step(batch, parent, parent, torch.ones(1, 1))
    half = model.step(batch, parent * 0.5, parent * 0.5, torch.full((1, 1), 0.5))
    # Assert : l'état initial complète l'héritage selon 1 − poids
    assert not torch.allclose(born.h, child.h) and not torch.allclose(half.h, child.h)
    h0 = torch.zeros_like(parent)
    h0[0, 0] = model.lstm.h0.detach()
    with_init = model.step(batch, h0, model.lstm.c0.detach().expand_as(parent), torch.ones(1, 1))
    assert torch.allclose(with_init.h, born.h, atol=1e-6)


@pytest.mark.unit
def test_config_rejects_an_unknown_gat_order():
    with pytest.raises(ValueError):
        ModelConfig(gat_order="sideways")


@pytest.mark.unit
def test_node_without_sources_gives_finite_outputs():
    # Arrange
    torch.manual_seed(0)
    model = _randomise(Forecaster(CFG))
    frame = node_frame([1, 2], [(10, 10), (30, 12)], k=[0, 2])
    # Act
    out = _step(model, [frame])
    # Assert
    assert torch.isfinite(out.sources).all() and torch.isfinite(out.h).all()
    assert not out.keep[0, 0].any()


@pytest.mark.unit
@pytest.mark.parametrize("bias", [-3.0, 3.0])
def test_keep_gate_falls_below_one_on_both_sides(bias):
    # Arrange
    model = Forecaster(CFG)
    with torch.no_grad():
        model.decoder.gate.bias.fill_(bias)
    # Act
    out = _step(model, [_frame()])
    out.keep.sum().backward()
    # Assert : jamais au-dessus de 1, et un gradient de part et d'autre de z = 0
    real = _batch([_frame()]).src_mask
    assert (out.keep[real] < 1).all() and (out.keep[real] > 0).all()
    assert model.decoder.gate.bias.grad.abs() > 0


@pytest.mark.unit
@pytest.mark.parametrize("order", ["after", "sandwich"])
def test_states_carry_along_a_track_through_the_memory(order):
    # Arrange : la piste 1 vit trois cartes ; la piste 2 naît à la troisième
    torch.manual_seed(0)
    model = _randomise(Forecaster(dataclasses.replace(CFG, gat_order=order))).eval()
    frames = [node_frame([1], [(10, 10)], k=[2]),
              node_frame([1], [(11, 10)], k=[2], links=([0], [1], [1.0])),
              node_frame([1, 2], [(12, 10), (90, 90)], k=[2, 3], links=([0, 1], [1, 2], [1.0, 1.0]))]
    memory = TrackMemory.empty(1, model.state_dim, CPU)
    outs = []
    # Act
    for f in frames:
        batch = _batch([f])
        out = model.step(batch, *memory.inherit([(f.link_child, f.link_parent, f.link_share)], len(f.track_id)))
        memory = memory.store([f.track_id], out.h, out.c)
        outs.append(out)
    fresh = _step(model, [frames[2]])
    # Assert : la piste 1 dépend de son passé, la piste 2 (naissance) non
    assert not torch.allclose(outs[2].h[0, 0], fresh.h[0, 0])
    assert torch.allclose(outs[2].h[0, 1], fresh.h[0, 1], atol=1e-6)
    assert sorted(memory.slots[0]) == [1, 2]


@pytest.mark.unit
def test_backward_is_finite_with_padding_and_a_node_without_sources():
    # Arrange
    torch.manual_seed(0)
    model = _randomise(Forecaster(CFG))
    frames = [node_frame([1, 2], [(10, 10), (30, 12)], k=[0, 2]), node_frame([], [], k=[])]
    # Act
    out = _step(model, frames)
    (out.sources.square().sum() + out.keep.sum() + out.h.square().sum()).backward()
    # Assert
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


@pytest.mark.unit
def test_gradient_flows_back_through_time_to_the_first_step():
    # Arrange
    torch.manual_seed(0)
    model = _randomise(Forecaster(CFG))
    frames = [node_frame([1], [(10 + i, 10)], k=[2], links=(([0], [1], [1.0]) if i else ((), (), ())))
              for i in range(4)]
    memory = TrackMemory.empty(1, CFG.d_model, CPU)
    first_h = None
    # Act
    for f in frames:
        out = model.step(_batch([f]), *memory.inherit([(f.link_child, f.link_parent, f.link_share)], 1))
        first_h = out.h if first_h is None else first_h
        first_h.retain_grad()
        memory = memory.store([f.track_id], out.h, out.c)
    out.sources.square().sum().backward()
    # Assert
    assert first_h.grad is not None and first_h.grad.abs().sum() > 0


@pytest.mark.unit
def test_checkpointed_gat_gives_the_same_outputs_and_gradients():
    # Arrange
    torch.manual_seed(0)
    plain = _randomise(Forecaster(dataclasses.replace(CFG, checkpoint_gat=False)))
    ckpt = Forecaster(dataclasses.replace(CFG, checkpoint_gat=True))
    ckpt.load_state_dict(plain.state_dict())
    # Act
    grads = []
    for model in (plain, ckpt):
        out = _step(model.train(), [_frame()])
        out.sources.square().sum().backward()
        grads.append(model.gat.layers[0].left.weight.grad)
    # Assert
    assert torch.allclose(grads[0], grads[1], atol=1e-5)


@pytest.mark.unit
def test_half_precision_step_stays_finite_with_padding():
    # Arrange
    torch.manual_seed(0)
    model = _randomise(Forecaster(CFG))
    frames = [_frame(), node_frame([5], [(10, 10)], k=[1])]
    # Act
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = _step(model, frames)
    # Assert
    assert torch.isfinite(out.sources.float()).all() and torch.isfinite(out.keep.float()).all()


SANDWICH = dataclasses.replace(CFG, gat_order="sandwich")


@pytest.mark.unit
def test_untrained_sandwich_is_exactly_advection():
    # Arrange
    torch.manual_seed(0)
    model = Forecaster(SANDWICH)
    frame = _frame()
    # Act
    out = _step(model, [frame])
    # Assert
    batch = _batch([frame])
    assert torch.equal(out.sources, advect(batch.sources, batch.velocity, batch.src_mask))
    assert torch.equal(out.keep, batch.src_mask.float())


@pytest.mark.unit
@pytest.mark.parametrize(("order", "factor"), [("after", 1), ("before", 1), ("none", 1), ("sandwich", 2)])
def test_state_holds_one_block_per_lstm(order, factor):
    # Arrange
    model = Forecaster(dataclasses.replace(CFG, gat_order=order))
    # Act
    out = _step(model, [_frame()])
    # Assert
    assert model.state_dim == factor * CFG.d_model
    assert out.h.shape == out.c.shape == (1, 3, factor * CFG.d_model)
    assert (model.lstm2 is not None) == (order == "sandwich")


@pytest.mark.unit
def test_sandwich_state_is_the_two_lstm_states_side_by_side():
    # Arrange : état hérité différent dans chaque moitié
    torch.manual_seed(0)
    model = _randomise(Forecaster(SANDWICH)).eval()
    batch = _batch([node_frame([1], [(10, 10)], k=[2])])
    d = CFG.d_model
    h_in, c_in = torch.randn(1, 1, 2 * d), torch.randn(1, 1, 2 * d)
    weight = torch.ones(1, 1)
    # Act
    out = model.step(batch, h_in, c_in, weight)
    swapped = model.step(batch, torch.cat([h_in[..., :d], -h_in[..., d:]], -1), c_in, weight)
    # Assert : la première moitié est le LSTM des pistes seul ; la seconde moitié change la sortie
    h1, c1 = model.lstm(model.embed(batch, source_features(batch.sources, batch.center)), h_in[..., :d], c_in[..., :d], weight)
    assert torch.allclose(out.h[..., :d], h1, atol=1e-6) and torch.allclose(out.c[..., :d], c1, atol=1e-6)
    assert torch.allclose(swapped.h[..., :d], out.h[..., :d])
    assert not torch.allclose(swapped.h[..., d:], out.h[..., d:])
    assert not torch.allclose(swapped.sources, out.sources)


@pytest.mark.unit
def test_sandwich_births_take_both_learned_initial_states():
    # Arrange
    torch.manual_seed(0)
    model = _randomise(Forecaster(SANDWICH)).eval()
    batch = _batch([node_frame([1], [(10, 10)], k=[2])])
    zero = torch.zeros(1, 1, 2 * CFG.d_model)
    init_h = torch.cat([model.lstm.h0, model.lstm2.h0]).detach().view(1, 1, -1)
    init_c = torch.cat([model.lstm.c0, model.lstm2.c0]).detach().view(1, 1, -1)
    # Act
    born = model.step(batch, zero, zero, torch.zeros(1, 1))
    inherited = model.step(batch, init_h, init_c, torch.ones(1, 1))
    # Assert
    assert torch.allclose(born.h, inherited.h, atol=1e-6) and torch.allclose(born.c, inherited.c, atol=1e-6)


@pytest.mark.unit
def test_state_of_the_wrong_size_is_refused():
    # Arrange
    model = Forecaster(SANDWICH)
    batch = _batch([_frame()])
    wrong = torch.zeros(1, 3, CFG.d_model)
    # Act / Assert
    with pytest.raises(ValueError, match="état"):
        model.step(batch, wrong, wrong, torch.zeros(1, 3))


def _shifted_pair(offset=(40.0, 30.0)):
    centers = [(10, 10), (30, 12), (200, 200)]
    moved = [(x + offset[0], y + offset[1]) for x, y in centers]
    kwargs = dict(k=[3, 2, 4], velocity=[(1.5, -0.5), (2.0, 0.0), (-1.0, 1.0)])
    return node_frame([1, 2, 3], centers, **kwargs), node_frame([1, 2, 3], moved, **kwargs), offset


@pytest.mark.unit
@pytest.mark.parametrize("order", ["after", "sandwich"])
def test_position_free_model_moves_with_the_cells_and_ignores_where_they_are(order):
    # Arrange
    torch.manual_seed(0)
    model = _randomise(Forecaster(dataclasses.replace(CFG, gat_order=order, use_position=False))).eval()
    frame, moved, (dx, dy) = _shifted_pair()
    # Act
    a, b = _step(model, [frame]), _step(model, [moved])
    # Assert : même état, mêmes sources à la translation près
    assert torch.allclose(a.h, b.h, atol=1e-5) and torch.allclose(a.state, b.state, atol=1e-5)
    shift = torch.tensor([dx, dy]) * _batch([frame]).src_mask[..., None]
    assert torch.allclose(a.sources[..., :2] + shift, b.sources[..., :2], atol=1e-4)
    assert torch.allclose(a.sources[..., 2:], b.sources[..., 2:], atol=1e-5)
    assert torch.allclose(a.keep, b.keep, atol=1e-6)


@pytest.mark.unit
def test_model_with_position_sees_where_the_cells_are():
    # Arrange
    torch.manual_seed(0)
    model = _randomise(Forecaster(CFG)).eval()
    frame, moved, _ = _shifted_pair()
    # Act / Assert
    assert CFG.use_position
    assert not torch.allclose(_step(model, [frame]).h, _step(model, [moved]).h, atol=1e-4)


@pytest.mark.unit
@pytest.mark.parametrize("order", ["after", "before", "none", "sandwich"])
def test_step_exposes_the_state_given_to_the_decoder(order):
    # Arrange
    torch.manual_seed(0)
    model = _randomise(Forecaster(dataclasses.replace(CFG, gat_order=order))).eval()
    frame = _frame()
    batch = _batch([frame])
    # Act
    out = _step(model, [frame])
    sources, keep = model.decoder(batch, source_features(batch.sources, batch.center), out.state)
    # Assert
    assert out.state.shape == (1, 3, CFG.d_model)
    assert torch.equal(sources, out.sources) and torch.equal(keep, out.keep)


@pytest.mark.unit
def test_position_free_rollout_stays_equivariant_over_several_steps():
    # Arrange
    torch.manual_seed(0)
    model = _randomise(Forecaster(dataclasses.replace(CFG, use_position=False))).eval()
    frame, moved, (dx, dy) = _shifted_pair()
    # Act : trois pas, chacun sur les prédictions du précédent (état transmis tel quel)
    outs = []
    for f in (frame, moved):
        batch = _batch([f])
        out = _step(model, [f])
        for _ in range(2):
            batch = with_motion(batch, out.sources, out.keep)
            out = model.step(batch, out.h, out.c, torch.ones(1, 3))
        outs.append(out)
    # Assert
    a, b = outs
    shift = torch.tensor([dx, dy]) * _batch([frame]).src_mask[..., None]
    assert torch.allclose(a.state, b.state, atol=1e-4)
    assert torch.allclose(a.sources[..., :2] + shift, b.sources[..., :2], atol=1e-3)


@pytest.mark.unit
def test_position_free_model_still_sees_that_a_cell_is_cut_by_the_map_edge():
    # Arrange : D40 garde border_flag visible (aire tronquée)
    torch.manual_seed(0)
    model = _randomise(Forecaster(dataclasses.replace(CFG, use_position=False))).eval()
    frame = _frame()
    cut = dataclasses.replace(frame, globals=frame.globals.copy())
    cut.globals[0, 7] = 1.0  # border_flag de la première cellule
    # Act / Assert
    assert not torch.allclose(_step(model, [frame]).state[0, 0], _step(model, [cut]).state[0, 0], atol=1e-5)


@pytest.mark.unit
def test_position_mask_is_not_saved_so_old_checkpoints_load_into_either_setting():
    # Arrange : poids et configuration d'avant l'option
    torch.manual_seed(0)
    old = Forecaster(CFG).state_dict()
    old_cfg = {k: v for k, v in dataclasses.asdict(CFG).items() if k != "use_position"}
    # Act
    loaded = Forecaster(ModelConfig(**old_cfg))
    loaded.load_state_dict(old)
    free = Forecaster(dataclasses.replace(CFG, use_position=False))
    free.load_state_dict(old)
    # Assert
    assert "embed.global_mask" not in old and ModelConfig(**old_cfg).use_position
    assert free.embed.global_mask[[0, 1]].tolist() == [0.0, 0.0] and free.embed.global_mask[2:].all()
