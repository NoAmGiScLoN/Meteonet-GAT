"""Constructeur du magasin de cibles, de bout en bout : deux mois synthétiques, vrais tracker v2 et jeu de nœuds."""
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import torch

import node_build
import target_build
import track_run
from cell_delimitation import MISSING, segment
from node_store import open_month as open_nodes
from npz_stream import iter_file_frames
from source_encoder import EncoderConfig, SourceEncoder
from target_store import open_month
from tracking_synth import DEFAULT_SHAPE, rain_frame, write_npz_files

CFG = EncoderConfig(base_ch=8, depth=2, cap=8)
N_PER_MONTH = 10
JAN_START = datetime(2016, 1, 31, 23, 0)
FILES = ("cells.parquet", "cell_bits.npy", "cell_values.npy", "frames.parquet", "missing_ref.npy",
         "missing_xor.npy", "untracked.npy")


def _blobs(i: int) -> list[tuple]:
    return [(30, 10 + 2 * i, 6, 6, 60), (12 + i, 60, 3, 3.5, 50), (45, 40, 9, 12, 80), (5, 75, 1.5, 1.5, 30)]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("monde")
    jan = [JAN_START + timedelta(minutes=5 * i) for i in range(N_PER_MONTH)]
    feb = [datetime(2016, 2, 1) + timedelta(minutes=5 * i) for i in range(N_PER_MONTH)]
    maps = [rain_frame(DEFAULT_SHAPE, _blobs(i), missing=(0, 3 + i % 2, 0, 20)) for i in range(2 * N_PER_MONTH)]
    write_npz_files(root / "DATA", [(2016, 1, 1, jan[:5], maps[:5]), (2016, 1, 2, jan[5:], maps[5:N_PER_MONTH]),
                                    (2016, 2, 1, feb, maps[N_PER_MONTH:])])
    assert track_run.main(["--start", "2016-01", "--end", "2016-02", "--out", str(root / "track"),
                           "--data-dir", str(root / "DATA")]) == 0
    torch.manual_seed(0)
    torch.save({"encoder": CFG, "model": SourceEncoder(CFG).state_dict()}, root / "enc.pt")
    assert node_build.main(["--start", "2016-01", "--end", "2016-02", "--tracker-dir", str(root / "track"),
                            "--ckpt", str(root / "enc.pt"), "--data-dir", str(root / "DATA"),
                            "--out", str(root / "nodes"), "--device", "cpu", "--threshold", "0.01",
                            "--workers", "0"]) == 0
    return root


def _args(world: Path, out: Path, *extra: str) -> list[str]:
    return ["--start", "2016-01", "--end", "2016-02", "--tracker-dir", str(world / "track"),
            "--nodes-dir", str(world / "nodes"), "--data-dir", str(world / "DATA"), "--out", str(out),
            "--workers", "0", *extra]


def _digest(out: Path) -> dict[str, str]:
    return {f"{m.name}/{f}": hashlib.sha256((m / f).read_bytes()).hexdigest()
            for m in sorted(out.glob("2016-*")) for f in FILES}


def _frames(world: Path) -> dict:
    return {t: R for p in sorted((world / "DATA").rglob("*.npz")) for t, R in iter_file_frames(p, None, None)}


@pytest.mark.unit
def test_every_node_gets_its_radar_cell_and_frames_are_complete(world, tmp_path):
    out = tmp_path / "targets"
    assert target_build.main(_args(world, out)) == 0
    frames = _frames(world)
    for month in ("2016-01", "2016-02"):
        m, nodes = open_month(out / month), open_nodes(world / "nodes" / month)
        assert len(m.cells) == len(nodes.nodes) > 0
        assert len(m.frames) == N_PER_MONTH
        for i in range(len(m.cells)):
            row = m.cells.iloc[i]
            R = frames[row.timestamp.to_pydatetime()]
            labels, _, _ = segment(R)
            y0, x0, mask, raw = m.cell_crop(i)
            window = labels[y0:y0 + mask.shape[0], x0:x0 + mask.shape[1]]
            assert np.array_equal(mask, window == row.local_id)
            assert np.array_equal(raw[mask], R[y0:y0 + mask.shape[0], x0:x0 + mask.shape[1]][mask])
        for j in range(len(m.frames)):
            R = frames[m.frames.timestamp.iat[j].to_pydatetime()]
            assert np.array_equal(m.frame_missing(j), R == MISSING)
        summary = json.loads((out / month / "month_summary.json").read_text())
        assert summary["n_cells"] == len(nodes.nodes)


@pytest.mark.unit
def test_untracked_pixels_are_rain_outside_tracked_cells(world, tmp_path):
    out = tmp_path / "targets"
    assert target_build.main(_args(world, out)) == 0
    frames = _frames(world)
    m = open_month(out / "2016-01")
    assert sum(m.frames.n_untracked) > 0  # la petite cellule de 30 px n'est pas suivie
    for j in range(len(m.frames)):
        t = m.frames.timestamp.iat[j]
        labels, _, _ = segment(frames[t.to_pydatetime()])
        tracked = m.cells[m.cells.timestamp == t].local_id.to_numpy()
        want = np.flatnonzero((labels > 0) & ~np.isin(labels, tracked))
        assert np.array_equal(m.frame_untracked(j), want)


@pytest.mark.unit
def test_output_does_not_depend_on_worker_count(world, tmp_path):
    assert target_build.main(_args(world, tmp_path / "w0")) == 0
    assert target_build.main(_args(world, tmp_path / "w2", "--workers", "2")) == 0
    assert _digest(tmp_path / "w0") == _digest(tmp_path / "w2")


@pytest.mark.unit
def test_resume_skips_done_months_and_redoes_unfinished_ones(world, tmp_path, monkeypatch):
    out = tmp_path / "targets"
    assert target_build.main(_args(world, out)) == 0
    before = _digest(out)
    (out / "2016-02" / "DONE").unlink()
    built = []
    real = target_build.finish_month
    monkeypatch.setattr(target_build, "finish_month",
                        lambda month, *a, **k: (built.append(month), real(month, *a, **k))[1])
    assert target_build.main(_args(world, out, "--resume")) == 0
    assert built == ["2016-02"] and _digest(out) == before


@pytest.mark.unit
def test_existing_output_needs_resume_or_overwrite(world, tmp_path):
    out = tmp_path / "targets"
    assert target_build.main(_args(world, out)) == 0
    with pytest.raises(FileExistsError):
        target_build.main(_args(world, out))
    assert target_build.main(_args(world, out, "--overwrite")) == 0


@pytest.mark.unit
def test_resume_against_another_node_dataset_is_refused(world, tmp_path):
    out = tmp_path / "targets"
    assert target_build.main(_args(world, out)) == 0
    config = json.loads((world / "nodes" / "run_config.json").read_text())
    other = tmp_path / "nodes2"
    shutil.copytree(world / "nodes", other)
    (other / "run_config.json").write_text(json.dumps({**config, "node_format": 999}))
    args = _args(world, out, "--resume")
    args[args.index("--nodes-dir") + 1] = str(other)
    with pytest.raises(ValueError):
        target_build.main(args)


@pytest.mark.unit
def test_missing_node_month_is_refused(world, tmp_path):
    args = _args(world, tmp_path / "t")
    args[args.index("--end") + 1] = "2016-03"
    with pytest.raises(FileNotFoundError):
        target_build.main(args)


@pytest.mark.unit
def test_smoke_report_projects_full_run(world, tmp_path):
    report = tmp_path / "smoke.json"
    assert target_build.main(_args(world, tmp_path / "t", "--smoke-report", str(report))) == 0
    r = json.loads(report.read_text())
    assert r["frames"] == 2 * N_PER_MONTH and r["projected_hours_full"] > 0 and r["bytes_per_frame"] > 0


@pytest.mark.unit
def test_resume_redoes_a_month_built_on_another_window(world, tmp_path, monkeypatch):
    out = tmp_path / "targets"
    short = _args(world, out, "--end-time", "2016-02-01T00:20")
    assert target_build.main(short) == 0
    assert len(open_month(out / "2016-02").frames) == 5
    built = []
    real = target_build.finish_month
    monkeypatch.setattr(target_build, "finish_month",
                        lambda month, *a, **k: (built.append(month), real(month, *a, **k))[1])
    assert target_build.main(_args(world, out, "--resume")) == 0
    assert built == ["2016-02"] and len(open_month(out / "2016-02").frames) == N_PER_MONTH


@pytest.mark.unit
def test_builder_and_store_import_without_torch():
    code = "import sys, target_build, target_store, seq_windows; sys.exit('torch' in sys.modules)"
    root = Path(__file__).resolve().parent.parent
    result = subprocess.run([sys.executable, "-c", code], env={"PYTHONPATH": str(root / "src")}, timeout=120)
    assert result.returncode == 0
