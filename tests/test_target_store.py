"""Magasin des cibles radar (E9) : pixels de chaque cellule suivie, cellules non suivies, pixels manquants."""
from dataclasses import replace
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from cell_delimitation import MISSING, segment
from node_crops import crop_tracked
from target_store import (DONE, TargetValidationError, assemble, concat_months, frame_part, open_month,
                          validate_month, write_month)
from tracking_synth import rain_frame

SHAPE = (60, 80)
T0 = datetime(2016, 1, 1, 12, 0)


def _frame(shift: int = 0, missing=(0, 4, 70, 80)) -> np.ndarray:
    return rain_frame(SHAPE, [(10, 10 + shift, 2.6, 5, 40), (40, 15 + shift, 4.5, 8.5, 60),
                              (30, 55 + shift, 11, 17, 80)], missing=missing)


def _table(R: np.ndarray, t: datetime, tracked_ids=None) -> pd.DataFrame:
    labels, n, _ = segment(R)
    area = np.bincount(labels.ravel(), minlength=n + 1)[1:]
    yy, xx = np.indices(labels.shape)
    cy = np.bincount(labels.ravel(), weights=yy.ravel(), minlength=n + 1)[1:] / np.maximum(area, 1)
    cx = np.bincount(labels.ravel(), weights=xx.ravel(), minlength=n + 1)[1:] / np.maximum(area, 1)
    table = pd.DataFrame({"timestamp": pd.Timestamp(t), "local_id": np.arange(1, n + 1),
                          "track_id": 100 + np.arange(1, n + 1), "area_px": area, "cy": cy, "cx": cx})
    return table if tracked_ids is None else table[table.local_id.isin(tracked_ids)].reset_index(drop=True)


def _arrays(table: pd.DataFrame):
    return tuple(table[c].to_numpy() for c in ("local_id", "track_id", "area_px", "cy", "cx"))


def _parts(frames, tracked_ids):
    return [frame_part(R, t, *_arrays(_table(R, t, tracked_ids))) for t, R in frames]


def _month(n_frames: int = 3, tracked_ids=(1, 3)):
    """Cartes successives ; la zone manquante change à la deuxième carte."""
    frames = [(T0 + timedelta(minutes=5 * i), _frame(shift=i, missing=(0, 6, 66, 80) if i == 1 else (0, 4, 70, 80)))
              for i in range(n_frames)]
    return frames, _parts(frames, tracked_ids)


def _nodes_of(parts) -> pd.DataFrame:
    """Table de nœuds attendue (mêmes clés et fenêtres que node_store) pour des parties de cartes."""
    cols = ["timestamp", "local_id", "track_id", "area_px", "y0", "x0", "h", "w"]
    rows = [(pd.Timestamp(int(t)), *map(int, rest))
            for p in parts for t, *rest in zip(p.t_ns, p.local_id, p.track_id, p.area, p.y0, p.x0, p.h, p.w)]
    return pd.DataFrame(rows, columns=cols)


@pytest.mark.unit
def test_frame_part_stores_each_tracked_cell_exactly():
    R = _frame()
    table = _table(R, T0, tracked_ids=(1, 3))
    m = assemble([frame_part(R, T0, *_arrays(table))], SHAPE)
    crops = crop_tracked(R, T0, *_arrays(table))
    assert len(m.cells) == len(crops) == 2
    for i, c in enumerate(crops):
        y0, x0, mask, raw = m.cell_crop(i)
        assert (y0, x0) == (c.y0, c.x0)
        assert np.array_equal(mask, c.cell_mask) and np.array_equal(raw, c.raw)


@pytest.mark.unit
def test_untracked_and_missing_pixels_are_recorded_per_frame():
    R = _frame()
    m = assemble([frame_part(R, T0, *_arrays(_table(R, T0, tracked_ids=(1, 3))))], SHAPE)
    labels, _, _ = segment(R)
    assert np.array_equal(m.frame_untracked(0), np.flatnonzero(labels == 2))
    assert np.array_equal(m.frame_missing(0), R == MISSING)


@pytest.mark.unit
def test_round_trip_is_bit_identical_and_missing_changes_are_kept(tmp_path):
    frames, parts = _month()
    m = assemble(parts, SHAPE)
    write_month(tmp_path / "2016-01", m, {"month": "2016-01"})
    back = open_month(tmp_path / "2016-01")
    pd.testing.assert_frame_equal(back.cells, m.cells)
    pd.testing.assert_frame_equal(back.frames, m.frames)
    for name in ("bits", "values", "missing_ref", "missing_xor", "untracked"):
        assert np.array_equal(getattr(back, name), getattr(m, name)), name
    for j, (_, R) in enumerate(frames):
        assert np.array_equal(back.frame_missing(j), R == MISSING)
    assert (tmp_path / "2016-01" / DONE).exists()


@pytest.mark.unit
def test_concatenated_file_chunks_keep_crops_and_missing_masks():
    frames, parts = _month(n_frames=4)
    whole = concat_months([assemble(parts[:2], SHAPE), assemble(parts[2:], SHAPE)], SHAPE)
    single = assemble(parts, SHAPE)
    assert len(whole.missing_ref) == 2
    validate_month(whole, _nodes_of(parts), SHAPE)
    for j, (_, R) in enumerate(frames):
        assert np.array_equal(whole.frame_missing(j), R == MISSING)
        assert np.array_equal(whole.frame_untracked(j), single.frame_untracked(j))
    for i in range(len(single.cells)):
        a, b = whole.cell_crop(i), single.cell_crop(i)
        assert a[:2] == b[:2] and np.array_equal(a[2], b[2]) and np.array_equal(a[3], b[3])


@pytest.mark.unit
def test_validate_accepts_matching_nodes_and_rejects_mismatch():
    _, parts = _month()
    m = assemble(parts, SHAPE)
    nodes = _nodes_of(parts)
    validate_month(m, nodes, SHAPE)
    with pytest.raises(TargetValidationError, match="x0"):
        validate_month(m, nodes.assign(x0=nodes.x0 + 1), SHAPE)
    with pytest.raises(TargetValidationError, match="cellules"):
        validate_month(m, nodes.iloc[1:], SHAPE)


@pytest.mark.unit
def test_validate_rejects_mask_whose_area_differs():
    _, parts = _month()
    m = assemble(parts, SHAPE)
    bits = m.bits.copy()
    bits[0] ^= 0x80  # premier pixel de la première fenêtre basculé
    with pytest.raises(TargetValidationError, match="aire"):
        validate_month(replace(m, bits=bits), _nodes_of(parts), SHAPE)


@pytest.mark.unit
def test_validate_rejects_node_timestamp_without_frame():
    _, parts = _month()
    m = assemble(parts[1:], SHAPE)
    with pytest.raises(TargetValidationError):
        validate_month(m, _nodes_of(parts), SHAPE)


@pytest.mark.unit
def test_open_refuses_unfinished_month(tmp_path):
    _, parts = _month()
    write_month(tmp_path / "m", assemble(parts, SHAPE), {})
    (tmp_path / "m" / DONE).unlink()
    with pytest.raises(FileNotFoundError):
        open_month(tmp_path / "m")


@pytest.mark.unit
def test_frame_without_tracked_cells_and_empty_month(tmp_path):
    R = _frame()
    m = assemble([frame_part(R, T0, *_arrays(_table(R, T0, tracked_ids=())))], SHAPE)
    assert len(m.cells) == 0 and len(m.frames) == 1
    assert len(m.frame_untracked(0)) == (segment(R)[0] > 0).sum()
    write_month(tmp_path / "e", assemble([], SHAPE), {})
    empty = open_month(tmp_path / "e")
    assert len(empty.cells) == 0 and len(empty.frames) == 0


@pytest.mark.unit
def test_concat_refuses_chunks_of_another_frame_size():
    _, parts = _month()
    other = rain_frame((40, 50), [(20, 20, 4, 4, 60)])
    small = frame_part(other, T0 + timedelta(hours=1), *_arrays(_table(other, T0, tracked_ids=())))
    with pytest.raises(TargetValidationError, match="tailles"):
        concat_months([assemble(parts, SHAPE), assemble([small], (40, 50))], SHAPE)
