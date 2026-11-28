"""Lecture des cartes d'un npz MeteoNet une à une (mémoire constante) : égalité avec np.load et contrôles."""
import zipfile
from datetime import datetime, timedelta

import numpy as np
import pytest

import npz_stream
from npz_stream import FileFormatError, iter_file_frames
from tracking_synth import make_times, write_npz_files

SHAPE = (6, 7)
T0 = datetime(2016, 1, 1, 12, 0)


def _data(n: int) -> np.ndarray:
    rng = np.random.default_rng(n)
    return rng.integers(-1, 500, size=(n, *SHAPE)).astype(np.int16)


def _write(tmp_path, data, times, compressed=False):
    if not compressed:
        return write_npz_files(tmp_path, [(2016, 1, 1, times, data)])[0]
    path = tmp_path / "rainfall_NW_2016_01.1.npz"
    dates = np.empty(len(times), dtype=object)
    dates[:] = list(times)
    np.savez_compressed(path, data=data, dates=dates, miss_dates=np.empty(0, dtype=object))
    return path


@pytest.mark.unit
@pytest.mark.parametrize("compressed", [False, True])
def test_streamed_frames_equal_full_load(tmp_path, compressed):
    data, times = _data(5), make_times(5, T0)
    path = _write(tmp_path, data, times, compressed)
    out = list(iter_file_frames(path))
    assert [t for t, _ in out] == times
    for (_, R), expected in zip(out, data):
        assert R.dtype == np.int16 and np.array_equal(R, expected)
        assert not R.flags.writeable


@pytest.mark.unit
def test_window_keeps_only_frames_inside_bounds(tmp_path):
    data, times = _data(6), make_times(6, T0)
    path = _write(tmp_path, data, times, compressed=True)
    out = list(iter_file_frames(path, start=times[1], end=times[3]))
    assert [t for t, _ in out] == times[1:4]
    assert np.array_equal(out[0][1], data[1]) and np.array_equal(out[-1][1], data[3])


@pytest.mark.unit
def test_window_outside_file_yields_nothing(tmp_path):
    path = _write(tmp_path, _data(3), make_times(3, T0))
    assert list(iter_file_frames(path, start=T0 + timedelta(days=1))) == []


@pytest.mark.unit
def test_dates_length_mismatch_is_rejected_at_call(tmp_path):
    path = tmp_path / "rainfall_NW_2016_01.1.npz"
    dates = np.empty(4, dtype=object)
    dates[:] = make_times(4, T0)
    np.savez(path, data=_data(3), dates=dates)
    with pytest.raises(FileFormatError):
        iter_file_frames(path)  # sans itérer : contrôle à l'appel


@pytest.mark.unit
def test_empty_window_does_not_read_data(tmp_path, monkeypatch):
    path = _write(tmp_path, _data(3), make_times(3, T0))
    calls = []
    real_frames = npz_stream._frames
    monkeypatch.setattr(npz_stream, "_frames", lambda *a: (calls.append(a), real_frames(*a))[1])
    assert list(iter_file_frames(path, start=T0 + timedelta(days=1))) == []
    assert calls == []


@pytest.mark.unit
def test_start_after_end_is_rejected(tmp_path):
    path = _write(tmp_path, _data(3), make_times(3, T0))
    with pytest.raises(ValueError):
        iter_file_frames(path, start=T0 + timedelta(minutes=10), end=T0)


@pytest.mark.unit
def test_reading_stops_after_the_window(tmp_path):
    data, times = _data(4), make_times(4, T0)
    src = _write(tmp_path, data, times)
    path = tmp_path / "cut.npz"
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zout:
        for info in zin.infolist():
            payload = zin.read(info.filename)
            if info.filename == "data.npy":
                payload = payload[:-2 * SHAPE[0] * SHAPE[1]]  # dernière carte amputée, hors fenêtre
            zout.writestr(info.filename, payload)
    out = list(iter_file_frames(path, end=times[2]))
    assert [t for t, _ in out] == times[:3]


@pytest.mark.unit
def test_big_endian_int16_is_converted(tmp_path):
    data, times = _data(2), make_times(2, T0)
    path = tmp_path / "rainfall_NW_2016_01.1.npz"
    dates = np.empty(2, dtype=object)
    dates[:] = times
    np.savez(path, data=data.astype(">i2"), dates=dates)
    with np.load(path, allow_pickle=True) as z:
        assert z["data"].dtype.byteorder == ">"
    out = list(iter_file_frames(path))
    assert all(R.dtype == np.int16 and np.array_equal(R, d) for (_, R), d in zip(out, data))


@pytest.mark.unit
def test_first_date_off_grid_is_rejected(tmp_path):
    times = make_times(2, T0 + timedelta(minutes=2))
    path = _write(tmp_path, _data(2), times)
    with pytest.raises(ValueError):
        iter_file_frames(path)


@pytest.mark.unit
def test_non_zip_file_raises_file_format_error(tmp_path):
    path = tmp_path / "rainfall_NW_2016_01.1.npz"
    path.write_bytes(b"pas une archive")
    with pytest.raises(FileFormatError):
        iter_file_frames(path)


@pytest.mark.unit
def test_corrupt_deflate_stream_raises_file_format_error(tmp_path):
    data, times = _data(4), make_times(4, T0)
    path = _write(tmp_path, data, times, compressed=True)
    raw = bytearray(path.read_bytes())
    with zipfile.ZipFile(path) as z:
        info = z.getinfo("data.npy")
    start = info.header_offset + 30 + len(info.filename) + len(info.extra) + 200
    raw[start:start + 64] = bytes(64)
    path.write_bytes(bytes(raw))
    with pytest.raises(FileFormatError):
        list(iter_file_frames(path))


@pytest.mark.unit
@pytest.mark.parametrize("bad", [np.zeros((3, *SHAPE), dtype=np.float32), np.zeros((3, 6), dtype=np.int16),
                                 np.zeros((3, *SHAPE), dtype=np.int32)])
def test_wrong_dtype_or_rank_is_rejected(tmp_path, bad):
    path = tmp_path / "rainfall_NW_2016_01.1.npz"
    dates = np.empty(3, dtype=object)
    dates[:] = make_times(3, T0)
    np.savez(path, data=bad, dates=dates)
    with pytest.raises(FileFormatError):
        list(iter_file_frames(path))


@pytest.mark.unit
def test_non_increasing_times_are_rejected(tmp_path):
    times = make_times(3, T0)
    path = _write(tmp_path, _data(3), [times[0], times[2], times[1]])
    with pytest.raises(ValueError):
        list(iter_file_frames(path))


@pytest.mark.unit
def test_truncated_data_member_is_rejected(tmp_path):
    data, times = _data(3), make_times(3, T0)
    src = _write(tmp_path, data, times)
    path = tmp_path / "cut.npz"
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(path, "w") as zout:
        for info in zin.infolist():
            payload = zin.read(info.filename)
            if info.filename == "data.npy":
                payload = payload[:-SHAPE[0] * SHAPE[1]]  # une demi-carte manquante
            zout.writestr(info.filename, payload)
    with pytest.raises(FileFormatError):
        list(iter_file_frames(path))


@pytest.mark.unit
def test_missing_data_member_is_rejected(tmp_path):
    path = tmp_path / "rainfall_NW_2016_01.1.npz"
    dates = np.empty(1, dtype=object)
    dates[:] = [T0]
    np.savez(path, dates=dates)
    with pytest.raises(FileFormatError):
        list(iter_file_frames(path))
