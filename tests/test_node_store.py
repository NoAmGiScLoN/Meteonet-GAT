"""Stockage mensuel du jeu de nœuds : assemblage trié, validation, écriture atomique (DONE en dernier), lecture."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

import node_store
from cell_latent import EncodedBatch
from node_crops import EncodeBatch
from node_store import (NodeValidationError, assemble, load_nodes, month_dirs, open_month, validate_month,
                        write_month)
from source_encoder import EncoderConfig

CFG = EncoderConfig(base_ch=8, depth=2, cap=8)
FRAME_HW = (60, 80)
DIM = 4
T0 = pd.Timestamp("2016-01-01 12:00")


def _batch(keys, y0=10, x0=20, h=12, w=14):
    n = len(keys)
    arr = lambda v: np.full(n, v, dtype=np.int64)
    return EncodeBatch(x=torch.zeros(n, 3, 32, 32), t_ns=np.array([t.value for t, _ in keys], dtype=np.int64),
                       local_id=np.array([l for _, l in keys], dtype=np.int64),
                       track_id=np.array([100 + l for _, l in keys], dtype=np.int64), area=arr(140), y0=arr(y0),
                       x0=arr(x0), h=arr(h), w=arr(w), frame_hw=FRAME_HW)


def _encoded(keys, k=2, y0=10, x0=20, latent_dtype=np.float16):
    n = len(keys)
    K = np.full(n, k, dtype=np.int32) if np.isscalar(k) else np.asarray(k, dtype=np.int32)
    total = int(K.sum())
    src = np.zeros((total, 8), dtype=np.float32)
    src[:, 0] = x0 + np.arange(total) % 5
    src[:, 1] = y0 + np.arange(total) % 4
    src[:, 2] = np.repeat([l for _, l in keys], K)  # amplitude = étiquette : traçabilité dans les tests
    latent = np.repeat(np.array([[l] for _, l in keys], dtype=latent_dtype), DIM, axis=1)
    return EncodedBatch(latent=latent, K=K, sources=src)


def _tracked(keys):
    return pd.DataFrame({"timestamp": [t for t, _ in keys], "local_id": [l for _, l in keys],
                         "track_id": [100 + l for _, l in keys], "area_px": 140})


def _month(keys_parts):
    return assemble([(_batch(keys), _encoded(keys)) for keys in keys_parts], latent_dim=DIM)


KEYS_A = [(T0 + pd.Timedelta(minutes=5), 2), (T0, 3)]
KEYS_B = [(T0, 1)]


@pytest.mark.unit
def test_assemble_sorts_by_key_and_keeps_rows_aligned():
    m = _month([KEYS_A, KEYS_B])
    assert list(zip(m.nodes.timestamp, m.nodes.local_id)) == [(T0, 1), (T0, 3), (T0 + pd.Timedelta(minutes=5), 2)]
    assert m.latent[:, 0].tolist() == [1, 3, 2]
    assert m.nodes.src_offset.tolist() == [0, 2, 4] and m.nodes.K.tolist() == [2, 2, 2]
    for i, lid in enumerate(m.nodes.local_id):
        assert (m.sources_of(i)[:, 2] == lid).all()
    assert m.nodes.dtypes["timestamp"] == "datetime64[ns]"


@pytest.mark.unit
def test_assemble_of_nothing_is_an_empty_month():
    m = assemble([], latent_dim=DIM)
    assert len(m.nodes) == 0 and m.latent.shape == (0, DIM) and m.sources.shape == (0, 8)


@pytest.mark.unit
def test_validate_accepts_a_consistent_month():
    m = _month([KEYS_A, KEYS_B])
    validate_month(m, _tracked(KEYS_A + KEYS_B), FRAME_HW, CFG, DIM)


@pytest.mark.unit
@pytest.mark.parametrize("break_it", ["missing", "duplicate", "track", "nan", "out_of_frame", "out_of_crop",
                                      "too_many", "offsets", "dim", "extra", "unsorted", "area", "crop_edge"])
def test_validate_rejects_each_inconsistency(break_it):
    keys = KEYS_A + KEYS_B
    m = _month([KEYS_A, KEYS_B])
    tracked = _tracked(keys)
    nodes, latent, sources = m.nodes.copy(), m.latent.copy(), m.sources.copy()
    if break_it == "missing":
        tracked = _tracked(keys + [(T0, 9)])
    elif break_it == "duplicate":  # doublon cohérent (offsets, K, sources) : seule la clé en double est fautive
        dup = nodes.iloc[:1].assign(src_offset=len(sources))
        nodes = pd.concat([nodes.iloc[:1], dup, nodes.iloc[1:]], ignore_index=True)
        nodes["src_offset"] = np.cumsum(nodes.K.to_numpy()) - nodes.K.to_numpy()
        latent = np.vstack([latent[:1], latent[:1], latent[1:]])
        sources = np.vstack([sources[:2], sources[:2], sources[2:]])
    elif break_it == "track":
        nodes.loc[0, "track_id"] = 999
    elif break_it == "nan":
        sources[0, 3] = np.nan
    elif break_it == "out_of_frame":
        sources[0, 0] = FRAME_HW[1] + 5
    elif break_it == "out_of_crop":
        sources[0, 1] = 2.0  # au-dessus de y0 = 10
    elif break_it == "too_many":
        nodes.loc[0, "area_px"] = 14  # limite de compression : 1 source
    elif break_it == "offsets":
        nodes.loc[1, "src_offset"] = 3
    elif break_it == "dim":
        latent = latent[:, :2]
    elif break_it == "extra":
        tracked = _tracked(keys[1:])
    elif break_it == "unsorted":
        nodes = nodes.iloc[[1, 0, 2]].reset_index(drop=True)
    elif break_it == "area":
        tracked = tracked.assign(area_px=141)
    elif break_it == "crop_edge":
        nodes.loc[0, "w"] = FRAME_HW[1]  # x0 + w dépasse la carte
    broken = node_store.NodeMonth(nodes=nodes, latent=latent, sources=sources)
    with pytest.raises(NodeValidationError):
        validate_month(broken, tracked, FRAME_HW, CFG, DIM)


@pytest.mark.unit
def test_write_then_open_round_trips_bit_identical(tmp_path):
    m = _month([KEYS_A, KEYS_B])
    write_month(tmp_path / "2016-01", m, {"frames": 2})
    back = open_month(tmp_path / "2016-01", latent_dim=DIM)
    pd.testing.assert_frame_equal(back.nodes, m.nodes)
    assert np.array_equal(back.latent, m.latent) and back.latent.dtype == np.float16
    assert np.array_equal(back.sources, m.sources)
    summary = json.loads((tmp_path / "2016-01" / "month_summary.json").read_text())
    assert summary["frames"] == 2 and summary["node_format"] == node_store.NODE_FORMAT


@pytest.mark.unit
def test_empty_month_round_trips(tmp_path):
    write_month(tmp_path / "2016-01", assemble([], latent_dim=DIM), {})
    back = open_month(tmp_path / "2016-01", latent_dim=DIM)
    assert len(back.nodes) == 0 and back.latent.shape == (0, DIM)


@pytest.mark.unit
def test_done_is_written_last_and_removed_before_rewrite(tmp_path, monkeypatch):
    month = tmp_path / "2016-01"
    write_month(month, _month([KEYS_B]), {})
    assert (month / "DONE").exists()

    def boom(*_a, **_k):
        raise OSError("disque plein")

    monkeypatch.setattr(node_store, "atomic_npy", boom)
    with pytest.raises(OSError):
        write_month(month, _month([KEYS_A]), {})
    assert not (month / "DONE").exists()


@pytest.mark.unit
def test_open_refuses_unfinished_or_inconsistent_months(tmp_path):
    month = tmp_path / "2016-01"
    write_month(month, _month([KEYS_A, KEYS_B]), {})
    with pytest.raises(NodeValidationError):
        open_month(month, latent_dim=DIM + 1)
    np.save(month / "latent.npy", np.zeros((1, DIM), dtype=np.float16))
    with pytest.raises(NodeValidationError):
        open_month(month, latent_dim=DIM)
    (month / "DONE").unlink()
    with pytest.raises(FileNotFoundError):
        open_month(month, latent_dim=DIM)


@pytest.mark.unit
def test_month_dirs_and_load_nodes_cover_finished_months_only(tmp_path):
    write_month(tmp_path / "2016-02", _month([KEYS_A]), {})
    write_month(tmp_path / "2016-01", _month([KEYS_B]), {})
    (tmp_path / "2016-03").mkdir()  # inachevé
    assert [p.name for p in month_dirs(tmp_path)] == ["2016-01", "2016-02"]
    nodes = load_nodes(tmp_path)
    assert nodes.month.tolist() == ["2016-01", "2016-02", "2016-02"]
    assert nodes.latent_row.tolist() == [0, 0, 1]


@pytest.mark.unit
def test_ragged_sources_follow_their_node_after_sorting():
    # Arrange : K inégaux (dont 0), lots dans le désordre
    keys_a = [(T0 + pd.Timedelta(minutes=5), 7), (T0, 5)]
    keys_b = [(T0, 2)]
    m = assemble([(_batch(keys_a), _encoded(keys_a, k=[3, 0])), (_batch(keys_b), _encoded(keys_b, k=[1]))],
                 latent_dim=DIM)
    # Assert
    assert m.nodes.local_id.tolist() == [2, 5, 7] and m.nodes.K.tolist() == [1, 0, 3]
    assert m.nodes.src_offset.tolist() == [0, 1, 1]
    for i, lid in enumerate(m.nodes.local_id):
        assert (m.sources_of(i)[:, 2] == lid).all() and len(m.sources_of(i)) == m.nodes.K.iat[i]


@pytest.mark.unit
def test_float32_latent_is_stored_as_float16():
    m = assemble([(_batch(KEYS_B), _encoded(KEYS_B, latent_dtype=np.float32))], latent_dim=DIM)
    assert m.latent.dtype == np.float16


@pytest.mark.unit
def test_inconsistent_part_is_rejected():
    enc = _encoded(KEYS_A)
    bad = type(enc)(latent=enc.latent, K=enc.K, sources=enc.sources[:-1])
    with pytest.raises(NodeValidationError):
        assemble([(_batch(KEYS_A), bad)], latent_dim=DIM)


@pytest.mark.unit
def test_source_on_the_crop_edge_is_accepted():
    m = _month([KEYS_B])
    sources = m.sources.copy()
    sources[0, 0] = 20 + 14 - 1  # x0 + w - 1
    ok = node_store.NodeMonth(nodes=m.nodes, latent=m.latent, sources=sources)
    validate_month(ok, _tracked(KEYS_B), FRAME_HW, CFG, DIM)


@pytest.mark.unit
def test_open_detects_files_inconsistent_with_summary(tmp_path):
    month = tmp_path / "2016-01"
    write_month(month, _month([KEYS_A, KEYS_B]), {})
    _month([KEYS_B]).nodes.to_parquet(month / "nodes.parquet", index=False)  # fichier d'une autre écriture
    with pytest.raises(NodeValidationError):
        open_month(month, latent_dim=DIM)


@pytest.mark.unit
def test_load_nodes_refuses_missing_requested_months(tmp_path):
    write_month(tmp_path / "2016-01", _month([KEYS_B]), {})
    with pytest.raises(FileNotFoundError):
        load_nodes(tmp_path, months=["2016-01", "2016-02"])
