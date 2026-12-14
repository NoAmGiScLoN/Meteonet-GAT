"""Références du prévisionniste : persistance, advection par la vitesse du tracker, plancher de l'encodeur."""
import numpy as np
import pandas as pd
import pytest

from gat_baselines import METHODS, ideal_shifts, predictions
from window_data import GLOBAL_COLUMNS, FrameNodes

T = pd.Timestamp("2016-01-01 00:00")


def _frame(tracks, n_src, v, t_offset=0, links=((), (), ()), centers=None, areas=None) -> FrameNodes:
    n, k_max = len(tracks), max(n_src)
    sources = np.zeros((n, k_max, 8), np.float32)
    for i, k in enumerate(n_src):
        sources[i, :k, 0] = 10 + i + np.arange(k)  # X
        sources[i, :k, 1] = 20 + i  # Y
        sources[i, :k, 2] = 1.0
    glob = np.zeros((n, len(GLOBAL_COLUMNS)), np.float32)
    glob[:, GLOBAL_COLUMNS.index("v_y")] = [vy for vy, _ in v]
    glob[:, GLOBAL_COLUMNS.index("v_x")] = [vx for _, vx in v]
    if centers is not None:
        glob[:, GLOBAL_COLUMNS.index("cy")] = [cy for cy, _ in centers]
        glob[:, GLOBAL_COLUMNS.index("cx")] = [cx for _, cx in centers]
    glob[:, GLOBAL_COLUMNS.index("log_area")] = np.log(areas) if areas is not None else 0.0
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
def test_ideal_advection_moves_a_continuing_cell_by_its_true_displacement_not_its_velocity():
    # Arrange : la piste 1 va de (cy 20, cx 10) à (cy 18, cx 13) ; le tracker annonce (v_y 1, v_x 1)
    f0 = _frame([1], [2], [(1.0, 1.0)], centers=[(20.0, 10.0)])
    f1 = _frame([1], [2], [(0, 0)], 1, ([0], [1], [1.0]), centers=[(18.0, 13.0)])
    # Act
    pred = predictions([f0, f1], j=0, k=1, keep=np.array([True]))
    # Assert : X += dx = 3, Y += dy = −2 ; l'advection suit la vitesse
    np.testing.assert_allclose(pred["ideal_advection"][:, 0], pred["persistence"][:, 0] + 3.0)
    np.testing.assert_allclose(pred["ideal_advection"][:, 1], pred["persistence"][:, 1] - 2.0)
    np.testing.assert_array_equal(pred["ideal_advection"][:, 2:], pred["persistence"][:, 2:])
    np.testing.assert_allclose(pred["advection"][:, :2], pred["persistence"][:, :2] + 1.0)


@pytest.mark.unit
def test_ideal_advection_of_a_split_cell_follows_the_area_weighted_center_of_its_children():
    # Arrange : la piste 1 (cx 10) se scinde en 1 (aire 1, cx 12) et 8 (aire 3, cx 16) -> centre cx 15
    f0 = _frame([1], [1], [(0, 0)], centers=[(20.0, 10.0)])
    f1 = _frame([1, 8], [1, 1], [(0, 0), (0, 0)], 1, ([0, 1], [1, 1], [1.0, 1.0]),
                centers=[(20.0, 12.0), (20.0, 16.0)], areas=[1.0, 3.0])
    # Act
    shift, matched = ideal_shifts([f0, f1], j=0, k_max=1)[0]
    # Assert : (dx, dy)
    np.testing.assert_allclose(shift, [[5.0, 0.0]])
    assert matched.tolist() == [True]


@pytest.mark.unit
def test_ideal_advection_of_a_merge_moves_both_parents_by_the_merged_motion_and_keeps_their_offset():
    # Arrange : 1 (cx 10, part 0,75) et 2 (cx 30, part 0,25) fusionnent en 1 à cx 20 ; centre des parents 15
    f0 = _frame([1, 2], [1, 1], [(0, 0), (0, 0)], centers=[(20.0, 10.0), (20.0, 30.0)])
    f1 = _frame([1], [1], [(0, 0)], 1, ([0, 0], [1, 2], [0.75, 0.25]), centers=[(20.0, 20.0)])
    # Act
    shift, matched = ideal_shifts([f0, f1], j=0, k_max=1)[0]
    # Assert : déplacement commun de la masse fusionnée (+5 en x), pas de rapprochement
    np.testing.assert_allclose(shift, [[5.0, 0.0], [5.0, 0.0]])
    assert matched.tolist() == [True, True]


@pytest.mark.unit
def test_ideal_advection_follows_a_track_missing_for_one_frame():
    # Arrange : la piste 1 (cx 10) manque à la carte 1 et revient à cx 14 à la carte 2
    f0 = _frame([1], [1], [(0, 0)], centers=[(20.0, 10.0)])
    f1 = _frame([5], [1], [(0, 0)], 1, ([0], [5], [1.0]), centers=[(40.0, 40.0)])
    f2 = _frame([1, 5], [1, 1], [(0, 0), (0, 0)], 2, ([0, 1], [1, 5], [1.0, 1.0]),
                centers=[(21.0, 14.0), (40.0, 40.0)])
    # Act
    per_k = ideal_shifts([f0, f1, f2], j=0, k_max=2)
    # Assert : pas de descendant à 5 min (advection, vitesse nulle), vrai déplacement à 10 min
    assert per_k[0][1].tolist() == [False]
    np.testing.assert_allclose(per_k[1][0], [[4.0, 1.0]])
    assert per_k[1][1].tolist() == [True]


@pytest.mark.unit
def test_ideal_advection_falls_back_to_tracker_velocity_for_a_cell_that_dies():
    # Arrange : la piste 2 (vitesse v_y 1, v_x 2) disparaît à la carte 1
    f0 = _frame([1, 2], [1, 1], [(0, 0), (1.0, 2.0)], centers=[(20.0, 10.0), (30.0, 30.0)])
    f1 = _frame([1], [1], [(0, 0)], 1, ([0], [1], [1.0]), centers=[(20.0, 11.0)])
    f2 = _frame([1], [1], [(0, 0)], 2, ([0], [1], [1.0]), centers=[(20.0, 12.0)])
    # Act
    shift, matched = ideal_shifts([f0, f1, f2], j=0, k_max=2)[1]
    # Assert
    assert matched.tolist() == [True, False]
    np.testing.assert_allclose(shift, [[2.0, 0.0], [4.0, 2.0]])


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
