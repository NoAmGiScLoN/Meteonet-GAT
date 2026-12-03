"""Cibles denses d'une carte depuis le magasin : cellules gardées, cellules ignorées, non suivies, manquants."""
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from cell_delimitation import MISSING, segment
from target_frames import RAW_TO_MM_H, TargetSource
from target_store import assemble, frame_part, write_month
from tracking_synth import rain_frame

SHAPE = (60, 80)
T0 = datetime(2016, 1, 1, 12, 0)


def _frame(i: int) -> np.ndarray:
    return rain_frame(SHAPE, [(10, 10 + i, 2.6, 5, 40), (40, 15 + i, 4.5, 8.5, 60), (30, 55 + i, 11, 17, 80)],
                      missing=(0, 4, 70, 80))


def _parts(frames, tracked=(1, 3)):
    parts = []
    for t, R in frames:
        labels, n, _ = segment(R)
        area = np.bincount(labels.ravel(), minlength=n + 1)[1:]
        yy, xx = np.indices(labels.shape)
        cy = np.bincount(labels.ravel(), weights=yy.ravel(), minlength=n + 1)[1:] / area
        cx = np.bincount(labels.ravel(), weights=xx.ravel(), minlength=n + 1)[1:] / area
        ids = np.array([i for i in range(1, n + 1) if i in tracked])
        parts.append(frame_part(R, t, ids, ids + 100, area[ids - 1], cy[ids - 1], cx[ids - 1]))
    return parts


@pytest.fixture
def store(tmp_path):
    frames = [(T0 + timedelta(minutes=5 * i), _frame(i)) for i in range(2)]
    write_month(tmp_path / "2016-01", assemble(_parts(frames), SHAPE), {})
    return tmp_path, frames


@pytest.mark.unit
def test_kept_cells_carry_their_rate_and_everything_else_is_zero(store):
    root, frames = store
    t, R = frames[1]
    target = TargetSource(root).frame(pd.Timestamp(t), keep=np.array([True, True]))
    labels, _, _ = segment(R)
    tracked = np.isin(labels, [1, 3])
    assert np.allclose(target.rate[tracked], R[tracked] * RAW_TO_MM_H)
    assert not target.rate[~tracked].any()
    assert np.array_equal(target.valid, (R != MISSING) & (labels != 2))  # cellule 2 non suivie : ignorée


@pytest.mark.unit
def test_cells_not_kept_are_ignored_not_zero(store):
    root, frames = store
    t, R = frames[0]
    target = TargetSource(root).frame(pd.Timestamp(t), keep=np.array([True, False]))
    labels, _, _ = segment(R)
    assert not target.valid[labels == 3].any() and not target.rate[labels == 3].any()
    assert target.valid[labels == 1].all()


@pytest.mark.unit
def test_keep_must_match_the_frame_cells(store):
    root, frames = store
    with pytest.raises(ValueError, match="keep"):
        TargetSource(root).frame(pd.Timestamp(frames[0][0]), keep=np.array([True]))
    with pytest.raises(KeyError):
        TargetSource(root).frame(pd.Timestamp(T0 + timedelta(hours=1)), keep=np.zeros(0, dtype=bool))
