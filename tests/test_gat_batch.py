"""Mise en lot des cartes de nœuds pour le prévisionniste."""
import numpy as np
import pytest
import torch

from gat_batch import LatentStats, collate, global_features
from gat_synth import LATENT_DIM, node_frame
from window_data import GLOBAL_COLUMNS


@pytest.mark.unit
def test_collate_pads_nodes_and_sources_with_masks():
    # Arrange
    a = node_frame([1, 2], [(10, 20), (40, 30)], k=[3, 1], velocity=[(1.0, 2.0), (0.0, -1.0)])
    b = node_frame([5], [(100, 50)], k=[5])
    # Act
    batch = collate([a, b], LatentStats.identity(LATENT_DIM), torch.device("cpu"))
    # Assert
    assert batch.sources.shape == (2, 2, 5, 8)
    assert batch.node_mask.tolist() == [[True, True], [True, False]]
    assert batch.src_mask[0].sum(-1).tolist() == [3, 1] and batch.src_mask[1].sum(-1).tolist() == [5, 0]
    assert torch.equal(batch.sources[0, 0, :3], torch.from_numpy(a.sources[0, :3]))
    assert not batch.sources[0, 1, 1:].any() and not batch.sources[1, 1].any()
    assert batch.center[0].tolist() == [[10.0, 20.0], [40.0, 30.0]]
    assert batch.velocity[0].tolist() == [[1.0, 2.0], [0.0, -1.0]]


@pytest.mark.unit
def test_collate_standardises_the_latent_and_handles_an_empty_frame():
    # Arrange
    a = node_frame([1], [(10, 20)], k=[2])
    empty = node_frame([], [], k=[])
    stats = LatentStats(mean=np.full(LATENT_DIM, 1.0, np.float32), std=np.full(LATENT_DIM, 2.0, np.float32))
    # Act
    batch = collate([a, empty], stats, torch.device("cpu"))
    # Assert
    assert torch.allclose(batch.latent[0, 0], torch.from_numpy((a.latent[0] - 1.0) / 2.0))
    assert batch.node_mask[1].sum() == 0 and torch.isfinite(batch.globals).all()


@pytest.mark.unit
def test_global_features_are_scaled_and_finite_for_heavy_tails():
    # Arrange
    raw = np.zeros((2, len(GLOBAL_COLUMNS)), dtype=np.float32)
    raw[:, GLOBAL_COLUMNS.index("intensity_max")] = [0.0, 4168.0]
    raw[:, GLOBAL_COLUMNS.index("K")] = [0.0, 128.0]
    # Act
    feats = global_features(raw)
    # Assert
    assert feats.shape == raw.shape and np.isfinite(feats).all() and np.abs(feats).max() < 10


@pytest.mark.unit
def test_latent_stats_reject_non_positive_spread():
    with pytest.raises(ValueError):
        LatentStats(mean=np.zeros(2, np.float32), std=np.array([1.0, 0.0], np.float32))
