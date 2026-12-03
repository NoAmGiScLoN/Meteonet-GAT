"""Données d'une fenêtre du prévisionniste : nœuds par carte, variables du tracker, passage d'état par la lignée."""
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest
import torch

import node_build
import track_run
from node_store import open_month
from source_encoder import EncoderConfig, SourceEncoder
from tracking_synth import DEFAULT_SHAPE, rain_frame, write_npz_files
from window_data import GLOBAL_COLUMNS, NodeSource, descends_from, handover

T = pd.Timestamp("2016-01-01 00:05")


def _lineage(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["t", "parent_track", "child_track", "share_of_child"])


@pytest.mark.unit
def test_handover_continuation_merge_split_and_birth():
    lineage = _lineage([(T, 1, 1, 1.0), (T, 1, 3, 1.0), (T, 2, 4, 0.7), (T, 5, 4, 0.3)])
    child, parent, share = handover(lineage, np.array([1, 3, 4, 9]))
    got = sorted(zip(child.tolist(), parent.tolist(), share.astype(np.float64).round(3).tolist()))
    assert got == [(0, 1, 1.0), (1, 1, 1.0), (2, 2, 0.7), (2, 5, 0.3), (3, 9, 1.0)]  # 9 : lien vers elle-même


@pytest.mark.unit
def test_continuation_without_lineage_row_still_descends_and_births_do_not():
    # carte 1 : la piste 1 continue sans ligne de lignée (association par distance), la piste 7 naît
    tracks = [np.array([1]), np.array([1, 7])]
    links = [handover(_lineage([]), tracks[0]), handover(_lineage([]), tracks[1])]
    assert descends_from(tracks, links, 0, 1).tolist() == [True, False]


@pytest.mark.unit
def test_descends_from_follows_lineage_over_several_steps():
    # carte 0 : pistes 1, 2 ; carte 1 : 1 continue, 7 naît ; carte 2 : 1 se scinde en 1 et 8, 7 continue
    tracks = [np.array([1, 2]), np.array([1, 7]), np.array([1, 7, 8])]
    parents = [_lineage([]), _lineage([(T, 1, 1, 1.0)]), _lineage([(T, 1, 1, 1.0), (T, 1, 8, 1.0), (T, 7, 7, 1.0)])]
    links = [handover(p, t) for p, t in zip(parents, tracks)]
    assert descends_from(tracks, links, 0, 1).tolist() == [True, False]
    assert descends_from(tracks, links, 0, 2).tolist() == [True, False, True]
    assert descends_from(tracks, links, 1, 2).tolist() == [True, True, True]


def _blobs(i: int) -> list[tuple]:
    return [(30, 10 + 2 * i, 6, 6, 60), (12 + i, 60, 3, 3.5, 50), (45, 40, 9, 12, 80)]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("monde")
    times = [datetime(2016, 1, 10) + timedelta(minutes=5 * i) for i in range(12)]
    maps = [rain_frame(DEFAULT_SHAPE, _blobs(i) if i != 10 else []) for i in range(12)]  # carte 10 sans pluie
    write_npz_files(root / "DATA", [(2016, 1, 1, times[:6], maps[:6]), (2016, 1, 2, times[6:], maps[6:])])
    assert track_run.main(["--start", "2016-01", "--end", "2016-01", "--out", str(root / "track"),
                           "--data-dir", str(root / "DATA")]) == 0
    cfg = EncoderConfig(base_ch=8, depth=2, cap=8)
    torch.manual_seed(0)
    torch.save({"encoder": cfg, "model": SourceEncoder(cfg).state_dict()}, root / "enc.pt")
    assert node_build.main(["--start", "2016-01", "--end", "2016-01", "--tracker-dir", str(root / "track"),
                            "--ckpt", str(root / "enc.pt"), "--data-dir", str(root / "DATA"),
                            "--out", str(root / "nodes"), "--device", "cpu", "--threshold", "0.01",
                            "--workers", "0"]) == 0
    return root, times


@pytest.mark.unit
def test_window_frames_hold_every_node_with_tracker_variables(world):
    root, times = world
    source = NodeSource(root / "nodes", root / "track", latent_dims=np.array([0, 3, 5]))
    frames = source.window(pd.Timestamp(times[2]), 6)
    nodes = open_month(root / "nodes" / "2016-01")
    det = pd.read_parquet(root / "track" / "2016-01" / "detections.parquet")
    assert [f.t for f in frames] == [pd.Timestamp(t) for t in times[2:8]]
    for f in frames:
        want = nodes.nodes[nodes.nodes.timestamp == f.t]
        assert len(want) > 0 and f.track_id.tolist() == want.track_id.tolist()
        assert f.rows.tolist() == want.index.tolist() and f.month == "2016-01"
        assert np.allclose(f.latent, nodes.latent[want.index][:, [0, 3, 5]].astype(np.float32))
        for i, row in enumerate(want.index):
            k = int(nodes.nodes.K.iat[row])
            assert f.n_src[i] == k and np.array_equal(f.sources[i, :k], nodes.sources_of(row))
            assert not f.sources[i, k:].any()
        d = det.set_index(["timestamp", "local_id"]).loc[[(f.t, lid) for lid in want.local_id]]
        assert np.allclose(f.globals[:, GLOBAL_COLUMNS.index("v_x")], d.v_x.to_numpy())
        assert np.allclose(f.globals[:, GLOBAL_COLUMNS.index("cy")], d.cy.to_numpy())


@pytest.mark.unit
def test_window_links_continue_tracks_from_the_previous_frame(world):
    root, times = world
    source = NodeSource(root / "nodes", root / "track", latent_dims=np.array([0]))
    frames = source.window(pd.Timestamp(times[1]), 5)
    assert len(frames[0].link_child) == 0  # la première carte de la fenêtre ne reçoit aucun état
    for prev, cur in zip(frames, frames[1:]):
        continued = set(prev.track_id.tolist()) & set(cur.track_id.tolist())
        linked = {int(cur.track_id[c]) for c, p in zip(cur.link_child, cur.link_parent) if p == cur.track_id[c]}
        assert continued and continued <= linked


@pytest.mark.unit
def test_frame_without_nodes_is_empty(world):
    root, times = world
    source = NodeSource(root / "nodes", root / "track", latent_dims=np.array([0, 1]))
    frame = source.window(pd.Timestamp(times[10]), 1)[0]
    assert len(frame.track_id) == 0 and frame.latent.shape == (0, 2) and frame.globals.shape[0] == 0
