"""Écritures atomiques partagées (tracker v2, jeu de nœuds) : fichier temporaire voisin, fsync, os.replace."""
import os

import numpy as np
import pandas as pd
import pytest

import atomic_io
from atomic_io import atomic_npy, atomic_parquet, atomic_write_bytes


@pytest.mark.unit
def test_write_bytes_replaces_content_and_leaves_no_tmp(tmp_path):
    path = tmp_path / "x.bin"
    path.write_bytes(b"old")
    atomic_write_bytes(path, b"new")
    assert path.read_bytes() == b"new"
    assert [p.name for p in tmp_path.iterdir()] == ["x.bin"]


@pytest.mark.unit
def test_content_is_synced_before_replace(tmp_path, monkeypatch):
    calls = []
    real_replace = os.replace
    monkeypatch.setattr(atomic_io.os, "fsync", lambda fd: calls.append("fsync"))
    monkeypatch.setattr(atomic_io.os, "replace", lambda a, b: (calls.append("replace"), real_replace(a, b)))
    atomic_write_bytes(tmp_path / "x.bin", b"abc")
    assert calls.index("fsync") < calls.index("replace")


@pytest.mark.unit
def test_writer_failure_keeps_previous_file_and_removes_tmp(tmp_path):
    path = tmp_path / "a.npy"
    atomic_npy(path, np.zeros(3))
    with pytest.raises(ValueError):
        atomic_npy(path, np.array([{"x": 1}], dtype=object))  # pickle interdit
    assert np.array_equal(np.load(path), np.zeros(3))
    assert [p.name for p in tmp_path.iterdir()] == ["a.npy"]


@pytest.mark.unit
def test_fsync_error_is_not_swallowed(tmp_path, monkeypatch):
    def boom(_fd):
        raise OSError("EIO")

    monkeypatch.setattr(atomic_io.os, "fsync", boom)
    with pytest.raises(OSError):
        atomic_write_bytes(tmp_path / "x.bin", b"abc")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.unit
def test_parquet_round_trip_without_index(tmp_path):
    table = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}, index=[5, 6])
    atomic_parquet(table, tmp_path / "t.parquet")
    back = pd.read_parquet(tmp_path / "t.parquet")
    pd.testing.assert_frame_equal(back, table.reset_index(drop=True))
    assert [p.name for p in tmp_path.iterdir()] == ["t.parquet"]


@pytest.mark.unit
def test_npy_keeps_exact_name_dtype_and_values(tmp_path):
    arr = np.arange(12, dtype=np.float16).reshape(3, 4)
    atomic_npy(tmp_path / "latent.npy", arr)
    assert [p.name for p in tmp_path.iterdir()] == ["latent.npy"]
    back = np.load(tmp_path / "latent.npy")
    assert back.dtype == np.float16 and np.array_equal(back, arr)


@pytest.mark.unit
def test_failed_write_keeps_previous_file_and_removes_tmp(tmp_path, monkeypatch):
    path = tmp_path / "x.bin"
    path.write_bytes(b"old")

    def boom(*_args, **_kwargs):
        raise OSError("disque plein")

    monkeypatch.setattr(atomic_io.os, "replace", boom)
    with pytest.raises(OSError):
        atomic_write_bytes(path, b"new")
    assert path.read_bytes() == b"old"
    assert [p.name for p in tmp_path.iterdir()] == ["x.bin"]
