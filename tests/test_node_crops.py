"""Jeu de nœuds, côté processus de lecture : jointure tracker, recadrages, lots de même forme complétée."""
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from cell_delimitation import segment
from node_crops import (EncodeBatch, FileDone, FileUnit, NodeChunkDataset, NodeJoinError, bucket_batches,
                        crop_tracked, identity_collate, load_tracked, tracked_index)
from tracking_synth import make_times, rain_frame, write_npz_files

SHAPE = (60, 80)
T0 = datetime(2016, 1, 1, 12, 0)
MULTIPLE = 32


def _frame(shift: int = 0) -> np.ndarray:
    # trois cellules : ~40 px (hystérésis), ~120 px, ~600 px ; zone manquante près de la grande
    return rain_frame(SHAPE, [(10, 10 + shift, 2.6, 5, 40), (40, 15 + shift, 4.5, 8.5, 60),
                              (30, 55 + shift, 11, 17, 80)], missing=(0, 4, 70, 80))


def _labels_table(R: np.ndarray, t: datetime, track_of=lambda lid: 100 + lid) -> pd.DataFrame:
    labels, n, _ = segment(R)
    area = np.bincount(labels.ravel(), minlength=n + 1)[1:]
    yy, xx = np.indices(labels.shape)
    cy = np.bincount(labels.ravel(), weights=yy.ravel(), minlength=n + 1)[1:] / np.maximum(area, 1)
    cx = np.bincount(labels.ravel(), weights=xx.ravel(), minlength=n + 1)[1:] / np.maximum(area, 1)
    return pd.DataFrame({"timestamp": pd.Timestamp(t), "local_id": np.arange(1, n + 1),
                         "track_id": [track_of(lid) for lid in range(1, n + 1)], "area_px": area, "cy": cy, "cx": cx})


def _arrays(table: pd.DataFrame):
    return tuple(table[c].to_numpy() for c in ("local_id", "track_id", "area_px", "cy", "cx"))


@pytest.mark.unit
def test_crop_tracked_returns_one_crop_per_tracked_label_with_inputs():
    R = _frame()
    table = _labels_table(R, T0)
    crops = crop_tracked(R, T0, *_arrays(table))
    assert [c.local_id for c in crops] == table.local_id.tolist()
    assert [c.track_id for c in crops] == table.track_id.tolist()
    for c, area in zip(crops, table.area_px):
        assert c.cell_mask.sum() == area == c.area
        assert c.raw[c.cell_mask].min() > 0 and not c.raw[~c.cell_mask].any()
    assert min(table.area_px) < 50  # la cellule d'hystérésis est recadrée


@pytest.mark.unit
def test_invalid_mask_covers_missing_pixels():
    R = _frame()
    crops = crop_tracked(R, T0, *_arrays(_labels_table(R, T0)))
    for c in crops:
        window = R[c.y0:c.y0 + c.raw.shape[0], c.x0:c.x0 + c.raw.shape[1]]
        assert np.array_equal(c.invalid, window == -1)


@pytest.mark.unit
def test_area_mismatch_raises_join_error():
    R = _frame()
    ids, tracks, areas, cy, cx = _arrays(_labels_table(R, T0))
    with pytest.raises(NodeJoinError):
        crop_tracked(R, T0, ids, tracks, areas + np.array([0, 1, 0]), cy, cx)


@pytest.mark.unit
def test_swapped_equal_area_labels_raise_join_error():
    R = rain_frame(SHAPE, [(15, 15, 5, 5, 60), (15, 55, 5, 5, 60)])
    ids, tracks, areas, cy, cx = _arrays(_labels_table(R, T0))
    assert areas[0] == areas[1]
    with pytest.raises(NodeJoinError):
        crop_tracked(R, T0, ids[::-1].copy(), tracks, areas, cy, cx)


@pytest.mark.unit
def test_rate_channel_matches_training_conversion():
    from cell_shards import rate_mm_h
    R = np.arange(SHAPE[0] * SHAPE[1], dtype=np.int16).reshape(SHAPE) % 3000 + 9
    crop = crop_tracked(R, T0, *_arrays(_labels_table(R, T0)))[0]
    batch = bucket_batches([crop], SHAPE, MULTIPLE, 10 ** 7)[0]
    h, w = crop.raw.shape
    expected = torch.from_numpy(np.sqrt(np.clip(rate_mm_h(crop), 0, None)).astype(np.float32))
    assert torch.equal(batch.x[0, 0, :h, :w], expected)


@pytest.mark.unit
def test_unknown_label_raises_join_error():
    R = _frame()
    with pytest.raises(NodeJoinError):
        crop_tracked(R, T0, np.array([9]), np.array([1]), np.array([50]), np.array([1.0]), np.array([1.0]))


@pytest.mark.unit
def test_load_tracked_keeps_tracked_rows_sorted_and_checks_done(tmp_path):
    month = tmp_path / "2016-01"
    month.mkdir()
    det = pd.DataFrame({"timestamp": pd.to_datetime([T0, T0, T0]), "local_id": [3, 1, 2],
                        "track_id": [7, 0, 5], "area_px": [60, 20, 80], "cy": [1.0, 2.0, 3.0],
                        "cx": [1.0, 2.0, 3.0], "v_x": [0.0, 0.0, 0.0]})
    det.to_parquet(month / "detections.parquet", index=False)
    with pytest.raises(FileNotFoundError):
        load_tracked(month)
    (month / "DONE").write_bytes(b"")
    out = load_tracked(month)
    assert out.columns.tolist() == ["timestamp", "local_id", "track_id", "area_px", "cy", "cx"]
    assert out.local_id.tolist() == [2, 3] and out.track_id.tolist() == [5, 7]


@pytest.mark.unit
def test_load_tracked_rejects_duplicate_keys(tmp_path):
    month = tmp_path / "2016-01"
    month.mkdir()
    pd.DataFrame({"timestamp": pd.to_datetime([T0, T0]), "local_id": [1, 1], "track_id": [4, 5],
                  "area_px": [60, 60], "cy": [1.0, 1.0], "cx": [1.0, 1.0]}).to_parquet(month / "detections.parquet", index=False)
    (month / "DONE").write_bytes(b"")
    with pytest.raises(ValueError):
        load_tracked(month)


def _crops(n_frames: int = 3):
    out = []
    for i, t in enumerate(make_times(n_frames, T0)):
        R = _frame(shift=i)
        out += crop_tracked(R, t, *_arrays(_labels_table(R, t)))
    return out


@pytest.mark.unit
def test_buckets_never_mix_padded_shapes_and_respect_budget():
    crops = _crops()
    budget = 3 * MULTIPLE * MULTIPLE
    batches = bucket_batches(crops, SHAPE, MULTIPLE, budget)
    assert sum(len(b.local_id) for b in batches) == len(crops)
    for b in batches:
        B, C, Hp, Wp = b.x.shape
        assert C == 3 and Hp % MULTIPLE == 0 and Wp % MULTIPLE == 0
        assert B == 1 or B * Hp * Wp <= budget
        assert all(-(-h // MULTIPLE) * MULTIPLE == Hp for h in b.h)
        assert all(-(-w // MULTIPLE) * MULTIPLE == Wp for w in b.w)


@pytest.mark.unit
def test_oversized_cell_is_alone_in_its_batch():
    crops = _crops(1)
    batches = bucket_batches(crops, SHAPE, MULTIPLE, batch_px=1)
    assert [len(b.local_id) for b in batches] == [1] * len(crops)


@pytest.mark.unit
def test_buckets_do_not_depend_on_input_order():
    crops = _crops()
    a = bucket_batches(crops, SHAPE, MULTIPLE, 10 ** 6)
    b = bucket_batches(crops[::-1], SHAPE, MULTIPLE, 10 ** 6)
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert torch.equal(x.x, y.x) and np.array_equal(x.local_id, y.local_id) and np.array_equal(x.t_ns, y.t_ns)


@pytest.mark.unit
def test_batch_channels_follow_training_convention():
    crops = _crops(1)
    batch = bucket_batches(crops[:1], SHAPE, MULTIPLE, 10 ** 6)[0]
    c = crops[0]
    h, w = c.raw.shape
    rate = c.raw.astype(np.float32) * 12 / 100
    assert torch.allclose(batch.x[0, 0, :h, :w], torch.from_numpy(np.sqrt(rate)), atol=1e-6)
    assert torch.equal(batch.x[0, 1, :h, :w], torch.from_numpy(c.cell_mask).float())
    assert torch.equal(batch.x[0, 2, :h, :w], torch.from_numpy(~c.invalid).float())
    assert not batch.x[0, :, h:, :].any() and not batch.x[0, :, :, w:].any()
    assert batch.frame_hw == SHAPE


def _month_fixture(tmp_path: Path, n_files: int = 2, n_frames: int = 4):
    times = make_times(n_files * n_frames, T0)
    frames = [_frame(shift=i % 5) for i in range(len(times))]
    specs = [(2016, 1, k + 1, times[k * n_frames:(k + 1) * n_frames],
              np.stack(frames[k * n_frames:(k + 1) * n_frames])) for k in range(n_files)]
    paths = write_npz_files(tmp_path / "DATA", specs)
    month = tmp_path / "track" / "2016-01"
    month.mkdir(parents=True)
    table = pd.concat([_labels_table(R, t) for R, t in zip(frames, times)], ignore_index=True)
    table.to_parquet(month / "detections.parquet", index=False)
    (month / "DONE").write_bytes(b"")
    units = tuple(FileUnit(path=p, month="2016-01") for p in paths)
    return units, tmp_path / "track", table


def _collect(ds: NodeChunkDataset, workers: int):
    batches, done = [], []
    loader = DataLoader(ds, batch_size=None, num_workers=workers, collate_fn=identity_collate)
    for item in loader:
        if isinstance(item, FileDone):
            done.append(item)
        else:
            assert isinstance(item, EncodeBatch)
            batches.append(item)
    return batches, done


def _key(batches: list[EncodeBatch]):
    return sorted((int(t), int(l), float(b.x[i].sum())) for b in batches
                  for i, (t, l) in enumerate(zip(b.t_ns, b.local_id)))


@pytest.mark.unit
def test_dataset_covers_every_tracked_cell_and_reports_files(tmp_path):
    units, tracker_dir, table = _month_fixture(tmp_path)
    ds = NodeChunkDataset(files=units, tracker_dir=tracker_dir, chunk_frames=3, batch_px=10 ** 6, multiple=MULTIPLE)
    batches, done = _collect(ds, workers=0)
    assert len(_key(batches)) == len(table)
    assert [d.path for d in done] == [u.path for u in units]
    assert sum(len(d.timestamps) for d in done) == table.timestamp.nunique()


@pytest.mark.unit
def test_dataset_output_does_not_depend_on_worker_count(tmp_path):
    units, tracker_dir, _ = _month_fixture(tmp_path)
    ds = NodeChunkDataset(files=units, tracker_dir=tracker_dir, chunk_frames=3, batch_px=10 ** 6, multiple=MULTIPLE)
    serial, _ = _collect(ds, workers=0)
    parallel, done = _collect(ds, workers=2)
    assert _key(serial) == _key(parallel)
    assert sorted(d.path for d in done) == sorted(u.path for u in units)


@pytest.mark.unit
def test_tracked_index_groups_rows_by_timestamp():
    R = _frame()
    table = _labels_table(R, T0)
    index = tracked_index(table)
    ids, tracks, areas, cy, cx = index[pd.Timestamp(T0).value]
    assert ids.tolist() == table.local_id.tolist() and areas.tolist() == table.area_px.tolist()


@pytest.mark.unit
def test_missing_tracker_frame_in_file_raises(tmp_path):
    units, tracker_dir, table = _month_fixture(tmp_path)
    month = tracker_dir / "2016-01"
    extra = table[table.timestamp == table.timestamp.min()].assign(
        timestamp=table.timestamp.min() + pd.Timedelta(minutes=2))  # carte du tracker absente du fichier
    pd.concat([table, extra]).sort_values(["timestamp", "local_id"]).to_parquet(month / "detections.parquet",
                                                                                 index=False)
    ds = NodeChunkDataset(files=units[:1], tracker_dir=tracker_dir, chunk_frames=3, batch_px=10 ** 6,
                          multiple=MULTIPLE)
    with pytest.raises(NodeJoinError, match="rainfall_NW_2016_01.1.npz"):
        _collect(ds, workers=0)


@pytest.mark.unit
def test_file_window_restricts_frames(tmp_path):
    units, tracker_dir, table = _month_fixture(tmp_path)
    times = sorted(table.timestamp.unique())
    unit = FileUnit(path=units[0].path, month="2016-01", start=times[1], end=times[2])
    ds = NodeChunkDataset(files=(unit,), tracker_dir=tracker_dir, chunk_frames=3, batch_px=10 ** 6,
                          multiple=MULTIPLE)
    batches, done = _collect(ds, workers=0)
    assert len(done[0].timestamps) == 2
    assert {int(t) for b in batches for t in b.t_ns} == {pd.Timestamp(t).value for t in times[1:3]}
