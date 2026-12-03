"""Données d'entraînement du prévisionniste : statistiques du latent, fenêtres et cibles par origine."""
import numpy as np
import pandas as pd
import pytest

from gat_data import LATENT_MIN_STD, TrainWindowConfig, latent_stats, load_sample, train_windows
from gat_world import N_FRAMES, SPLIT, build_world
from node_store import month_dirs, open_month
from target_frames import TargetSource
from window_data import NodeSource, descends_from

WCFG = TrainWindowConfig(length=8, burn_in=2, horizon=3, origin_stride=2)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return build_world(tmp_path_factory.mktemp("monde"))


@pytest.mark.unit
def test_latent_stats_keep_only_varying_dims_of_the_selected_days(world):
    # Arrange
    latent = np.concatenate([np.asarray(open_month(d).latent, np.float64) for d in month_dirs(world / "nodes")])
    # Act
    dims, stats = latent_stats(world / "nodes", keep_day=lambda day: True)
    # Assert
    std = latent.std(0)
    assert dims.tolist() == np.flatnonzero(std >= LATENT_MIN_STD).tolist() and 0 < len(dims) < latent.shape[1]
    assert np.allclose(stats.mean, latent.mean(0)[dims], atol=1e-5)
    assert np.allclose(stats.std, std[dims], rtol=1e-4)
    with pytest.raises(ValueError):
        latent_stats(world / "nodes", keep_day=lambda day: False)


@pytest.mark.unit
def test_train_windows_follow_the_split_and_the_window_stride(world):
    # Act
    windows = train_windows(world / "targets", SPLIT, WCFG, frozenset())
    # Assert : 14 cartes, fenêtres de 8 au pas de 6
    assert len(windows) == (N_FRAMES - WCFG.length) // WCFG.stride + 1 == 2
    assert train_windows(world / "targets", "absent", WCFG, frozenset()).empty


@pytest.mark.unit
def test_sample_targets_cover_every_teacher_step_and_the_rollout_origins(world):
    # Arrange
    dims, _ = latent_stats(world / "nodes", keep_day=lambda day: True)
    nodes, targets = NodeSource(world / "nodes", world / "track", dims), TargetSource(world / "targets")
    start = train_windows(world / "targets", SPLIT, WCFG, frozenset()).start.iloc[0]
    # Act
    sample = load_sample(nodes, targets, start, WCFG)
    # Assert
    teacher = {(i, 1) for i in range(WCFG.burn_in - 1, WCFG.length - 1)}
    rollout = {(j, k) for j in WCFG.origins() for k in range(2, WCFG.horizon + 1)}
    assert set(sample.targets) == teacher | rollout and list(WCFG.origins()) == [1, 3]
    tracks = [f.track_id for f in sample.frames]
    links = [(f.link_child, f.link_parent, f.link_share) for f in sample.frames]
    for (j, k), got in sample.targets.items():
        want = targets.frame(sample.frames[j + k].t, descends_from(tracks, links, j, j + k))
        assert np.array_equal(got.rate, want.rate) and np.array_equal(got.valid, want.valid)
    assert sample.frames[0].t == pd.Timestamp(start) and len(sample.frames) == WCFG.length


@pytest.mark.unit
@pytest.mark.parametrize("kwargs", [dict(horizon=0), dict(origin_stride=0), dict(length=5, burn_in=2, horizon=4)])
def test_window_config_rejects_impossible_settings(kwargs):
    with pytest.raises(ValueError):
        TrainWindowConfig(**{**dict(length=8, burn_in=2, horizon=3, origin_stride=2), **kwargs})
