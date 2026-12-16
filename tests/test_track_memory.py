"""États LSTM tenus par piste et transmis par la lignée."""
import numpy as np
import pytest
import torch

from track_memory import TrackMemory, identity_links

D = 3


def _state(values):
    t = torch.tensor(values, dtype=torch.float32)
    return t, -t


@pytest.mark.unit
def test_new_memory_gives_zero_weight_to_every_node():
    # Arrange
    memory = TrackMemory.empty(batch=1, dim=D, device=torch.device("cpu"))
    # Act
    h, c, weight = memory.inherit([(np.array([0]), np.array([7]), np.array([1.0], np.float32))], n_nodes=2)
    # Assert
    assert h.shape == (1, 2, D) and not h.any() and not c.any() and weight.tolist() == [[0.0, 0.0]]


@pytest.mark.unit
def test_merge_sums_parent_states_by_share_and_split_copies_the_parent():
    # Arrange : pistes 1 et 2 fusionnent dans 3 (0.25 / 0.75) ; la piste 4 se scinde en 4 et 5
    h, c = _state([[[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]])
    memory = TrackMemory.empty(1, D, torch.device("cpu")).store([np.array([1, 2, 4])], h, c)
    links = (np.array([0, 0, 1, 2]), np.array([1, 2, 4, 4]), np.array([0.25, 0.75, 1.0, 1.0], np.float32))
    # Act
    h_in, c_in, weight = memory.inherit([links], n_nodes=3)
    # Assert
    assert torch.allclose(h_in[0, 0], torch.tensor([0.25, 0.75, 0.0]))
    assert torch.allclose(h_in[0, 1], torch.tensor([0.0, 0.0, 1.0])) and torch.equal(h_in[0, 1], h_in[0, 2])
    assert torch.allclose(c_in, -h_in) and weight.tolist() == [[1.0, 1.0, 1.0]]


@pytest.mark.unit
def test_unknown_parent_lowers_the_weight_and_coasting_tracks_keep_their_state():
    # Arrange : la piste 1 est vue à la carte 0, absente à la carte 1, de retour à la carte 2
    h0, c0 = _state([[[1.0, 2.0, 3.0]]])
    memory = TrackMemory.empty(1, D, torch.device("cpu")).store([np.array([1])], h0, c0)
    h1, c1 = _state([[[9.0, 9.0, 9.0]]])
    memory = memory.store([np.array([2])], h1, c1)
    links = (np.array([0, 1]), np.array([1, 99]), np.array([1.0, 0.4], np.float32))
    # Act
    h_in, _, weight = memory.inherit([links], n_nodes=2)
    # Assert
    assert torch.equal(h_in[0, 0], h0[0, 0]) and weight[0].tolist() == pytest.approx([1.0, 0.0])


@pytest.mark.unit
def test_store_is_out_of_place_and_keeps_gradients():
    # Arrange
    h = torch.ones(1, 1, D, requires_grad=True)
    empty = TrackMemory.empty(1, D, torch.device("cpu"))
    # Act
    memory = empty.store([np.array([3])], h * 2, h * 3)
    h_in, c_in, _ = memory.inherit([identity_links(np.array([3]))], n_nodes=1)
    (h_in.sum() + c_in.sum()).backward()
    # Assert
    assert empty.h.shape[1] == 0 and h.grad.tolist() == [[[5.0, 5.0, 5.0]]]


@pytest.mark.unit
def test_store_updates_existing_tracks_per_batch_element_and_skips_padding():
    # Arrange
    memory = TrackMemory.empty(2, D, torch.device("cpu"))
    first = torch.arange(2 * 2 * D, dtype=torch.float32).view(2, 2, D)
    memory = memory.store([np.array([1, 2]), np.array([1])], first, first)
    # Act : l'élément 0 met à jour la piste 2 ; l'élément 1 n'a qu'un nœud (le second est du remplissage)
    second = torch.full((2, 2, D), 100.0)
    memory = memory.store([np.array([2]), np.array([], np.int64)], second, second)
    h_in, _, weight = memory.inherit([identity_links(np.array([1, 2])), identity_links(np.array([1]))], n_nodes=2)
    # Assert
    assert torch.equal(h_in[0, 0], first[0, 0]) and torch.equal(h_in[0, 1], second[0, 0])
    assert torch.equal(h_in[1, 0], first[1, 0]) and weight[1].tolist() == [1.0, 0.0]


@pytest.mark.unit
def test_inherit_rejects_a_child_index_outside_the_frame():
    memory = TrackMemory.empty(1, D, torch.device("cpu"))
    with pytest.raises(ValueError):
        memory.inherit([(np.array([2]), np.array([1]), np.array([1.0], np.float32))], n_nodes=2)


@pytest.mark.unit
def test_shares_above_one_are_rescaled_to_a_convex_mix():
    # Arrange
    h, c = _state([[[1.0, 0, 0], [0, 1.0, 0]]])
    memory = TrackMemory.empty(1, D, torch.device("cpu")).store([np.array([1, 2])], h, c)
    links = (np.array([0, 0]), np.array([1, 2]), np.array([1.0, 1.0], np.float32))
    # Act
    h_in, _, weight = memory.inherit([links], n_nodes=1)
    # Assert
    assert torch.allclose(h_in[0, 0], torch.tensor([0.5, 0.5, 0.0])) and weight.tolist() == [[1.0]]


@pytest.mark.unit
def test_store_rejects_inconsistent_inputs():
    memory = TrackMemory.empty(1, D, torch.device("cpu"))
    h = torch.zeros(1, 1, D)
    with pytest.raises(ValueError):
        memory.store([np.array([1, 2])], h, h)  # plus de pistes que de nœuds
    with pytest.raises(ValueError):
        memory.store([np.array([1]), np.array([2])], h, h)  # deux éléments pour un lot de 1
    with pytest.raises(ValueError):
        memory.store([np.array([1, 1])], torch.zeros(1, 2, D), torch.zeros(1, 2, D))  # piste en double


@pytest.mark.unit
def test_detach_keeps_states_and_slots_but_cuts_the_graph():
    # Arrange
    h = torch.ones(1, 1, D, requires_grad=True)
    memory = TrackMemory.empty(1, D, torch.device("cpu")).store([np.array([4])], h * 2, h)
    # Act
    cut = memory.detach()
    # Assert
    assert not cut.h.requires_grad and torch.equal(cut.h, memory.h) and cut.slots == memory.slots


@pytest.mark.unit
def test_only_keeps_the_named_tracks_bit_identical_and_drops_the_rest():
    # Arrange : pistes 1, 2, 4 dans l'élément 0 ; piste 9 dans l'élément 1
    h, c = _state([[[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]], [[5.0, 5, 5], [0, 0, 0], [0, 0, 0]]])
    memory = TrackMemory.empty(2, D, torch.device("cpu")).store([np.array([1, 2, 4]), np.array([9])], h, c)
    links = [(np.array([0, 1]), np.array([4, 1]), np.ones(2, np.float32)), (np.array([0]), np.array([9]),
                                                                              np.ones(1, np.float32))]
    # Act
    kept = memory.only([{4, 1, 77}, set()])
    # Assert : états identiques pour les pistes gardées, rien pour les autres ; la mémoire d'origine est intacte
    assert sorted(kept.slots[0]) == [1, 4] and kept.slots[1] == {}
    before, after = memory.inherit(links, 2), kept.inherit(links, 2)
    assert torch.equal(before[0][0], after[0][0]) and torch.equal(before[1][0], after[1][0])
    assert not after[0][1].any() and after[2][1].tolist() == [0.0, 0.0]
    assert kept.h.shape[1] == 2 and sorted(memory.slots[0]) == [1, 2, 4]


@pytest.mark.unit
def test_only_with_nothing_to_keep_gives_an_empty_memory_that_still_inherits():
    # Arrange
    h, c = _state([[[1.0, 0, 0]]])
    memory = TrackMemory.empty(1, D, torch.device("cpu")).store([np.array([3])], h, c)
    # Act
    empty = memory.only([set()])
    h_in, _, weight = empty.inherit([(np.array([0]), np.array([3]), np.ones(1, np.float32))], 1)
    # Assert
    assert empty.h.shape == (1, 0, D) and not h_in.any() and weight.tolist() == [[0.0]]
