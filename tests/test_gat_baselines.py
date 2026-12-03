"""Références du prévisionniste : persistance, advection par la vitesse du tracker, plancher de l'encodeur."""
import numpy as np
import pandas as pd
import pytest

from gat_baselines import METHODS, predictions
from window_data import GLOBAL_COLUMNS, FrameNodes

T = pd.Timestamp("2016-01-01 00:00")


def _frame(tracks, n_src, v, t_offset=0, links=((), (), ())) -> FrameNodes:
    n, k_max = len(tracks), max(n_src)
    sources = np.zeros((n, k_max, 8), np.float32)
    for i, k in enumerate(n_src):
        sources[i, :k, 0] = 10 + i + np.arange(k)  # X
        sources[i, :k, 1] = 20 + i  # Y
        sources[i, :k, 2] = 1.0
    glob = np.zeros((n, len(GLOBAL_COLUMNS)), np.float32)
    glob[:, GLOBAL_COLUMNS.index("v_y")] = [vy for vy, _ in v]
    glob[:, GLOBAL_COLUMNS.index("v_x")] = [vx for _, vx in v]
    child, parent, share = (np.array(x, dtype=d) for x, d in zip(links, (np.int64, np.int64, np.float32)))
    return FrameNodes(t=T + pd.Timedelta(minutes=5 * t_offset), month="2016-01", rows=np.arange(n),
                      track_id=np.array(tracks, np.int64), latent=np.zeros((n, 1), np.float32), sources=sources,
                      n_src=np.array(n_src), globals=glob, link_child=child, link_parent=parent, link_share=share)


@pytest.mark.unit
def test_persistence_keeps_every_source_and_advection_shifts_by_k_velocities():
    frames = [_frame([1, 2], [2, 1], [(1.0, -2.0), (0.5, 0.0)]), _frame([1], [3], [(0, 0)], 1, ([0], [1], [1.0]))]
    keep = np.array([True])
    pred = predictions(frames, j=0, k=1, keep=keep)
    assert set(pred) == set(METHODS)
    assert len(pred["persistence"]) == 3
    np.testing.assert_array_equal(pred["persistence"][:2, :2], frames[0].sources[0, :2, :2])
    shifted = pred["advection"]
    np.testing.assert_allclose(shifted[:2, 0], frames[0].sources[0, :2, 0] - 2.0)
    np.testing.assert_allclose(shifted[:2, 1], frames[0].sources[0, :2, 1] + 1.0)
    np.testing.assert_allclose(shifted[2, :2], frames[0].sources[1, 0, :2] + [0.0, 0.5])
    np.testing.assert_array_equal(shifted[:, 2:], pred["persistence"][:, 2:])


@pytest.mark.unit
def test_advection_scales_with_horizon_and_encoder_uses_kept_target_cells():
    f0 = _frame([1], [1], [(1.0, 1.0)])
    f1 = _frame([1, 5], [2, 4], [(0, 0), (0, 0)], 1, ([0], [1], [1.0]))
    f2 = _frame([1, 5], [2, 4], [(0, 0), (0, 0)], 2, ([0, 1], [1, 5], [1.0, 1.0]))
    pred = predictions([f0, f1, f2], j=0, k=2, keep=np.array([True, False]))
    np.testing.assert_allclose(pred["advection"][0, :2], f0.sources[0, 0, :2] + 2.0)
    assert len(pred["encoder"]) == 2  # la piste 5 (née après j) n'est pas gardée
    np.testing.assert_array_equal(pred["encoder"], f2.sources[0, :2])


@pytest.mark.unit
def test_empty_origin_frame_predicts_no_source():
    f0 = _frame([1], [1], [(0, 0)])
    empty = FrameNodes(t=T, month="2016-01", rows=np.zeros(0, np.int64), track_id=np.zeros(0, np.int64),
                       latent=np.zeros((0, 1), np.float32), sources=np.zeros((0, 0, 8), np.float32),
                       n_src=np.zeros(0, np.int64), globals=np.zeros((0, len(GLOBAL_COLUMNS)), np.float32),
                       link_child=np.zeros(0, np.int64), link_parent=np.zeros(0, np.int64),
                       link_share=np.zeros(0, np.float32))
    pred = predictions([empty, f0], j=0, k=1, keep=np.array([False]))
    assert all(len(p) == 0 for p in pred.values())
