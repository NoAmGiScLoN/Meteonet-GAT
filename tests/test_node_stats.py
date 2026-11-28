"""Statistiques d'archive du jeu de nœuds (archive/E8_node_dataset/node_stats.py)."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("node_stats", ROOT / "archive" / "E8_node_dataset" / "node_stats.py")
node_stats = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(node_stats)


@pytest.mark.unit
def test_k_by_class_counts_and_medians_per_size_class():
    # Arrange
    area = np.array([40, 45, 100, 120, 300, 6000])
    K = np.array([2, 3, 5, 7, 20, 128])
    # Act
    table = node_stats.k_by_class(K, area, cap=128).set_index("class")
    # Assert
    assert table.loc["35-49", "cells"] == 2 and table.loc["35-49", "median"] == 2.5
    assert table.loc["50-199", "max"] == 7 and table.loc["1000-4999", "cells"] == 0
    assert table.loc[">=5000", "at_cap"] == 1 and table.loc["200-999", "at_cap"] == 0


@pytest.mark.unit
def test_latent_moments_merge_chunks_like_one_pass():
    # Arrange
    rng = np.random.default_rng(0)
    full = rng.normal(size=(50, 4)).astype(np.float16)
    full[:, 2] = 0  # dimension morte
    # Act
    m = node_stats.LatentMoments.empty(4)
    for chunk in (full[:20], full[20:]):
        m = m.add(chunk)
    table = m.table()
    # Assert
    as32 = full.astype(np.float64)
    assert np.allclose(table["mean"], as32.mean(0)) and np.allclose(table["std"], as32.std(0))
    assert table["always_zero"].tolist() == [False, False, True, False]
    assert np.allclose(table["abs_max"], np.abs(as32).max(0))


@pytest.mark.unit
def test_source_quantiles_name_the_eight_columns():
    sources = np.tile(np.arange(8, dtype=np.float32), (10, 1))
    sources[:, 6] = 0  # tau inutilisé en diff7
    table = node_stats.source_quantiles(sources)
    assert table.index.tolist() == ["X", "Y", "A", "a", "b", "theta", "unused_tau", "w"]
    assert table.loc["w", "50%"] == 7 and table.loc["unused_tau", "max"] == 0
