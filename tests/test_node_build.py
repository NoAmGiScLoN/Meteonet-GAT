"""Constructeur du jeu de nœuds, de bout en bout : deux mois synthétiques, sorties réelles du tracker v2."""
import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
import torch

import node_build
import track_run
from node_store import load_nodes, open_month
from source_encoder import EncoderConfig, SourceEncoder
from tracking_synth import DEFAULT_SHAPE, rain_frame, write_npz_files

CFG = EncoderConfig(base_ch=8, depth=2, cap=8)
N_PER_MONTH = 10
JAN_START = datetime(2016, 1, 31, 23, 0)  # janvier reste dans janvier
FILES = ("nodes.parquet", "latent.npy", "sources.npy")


def _blobs(i: int) -> list[tuple]:
    return [(30, 10 + 2 * i, 6, 6, 60), (12 + i, 60, 3, 3.5, 50), (45, 40, 9, 12, 80)]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("monde")
    jan = [JAN_START + timedelta(minutes=5 * i) for i in range(N_PER_MONTH)]
    feb = [datetime(2016, 2, 1) + timedelta(minutes=5 * i) for i in range(N_PER_MONTH)]  # écart de 15 min
    maps = [rain_frame(DEFAULT_SHAPE, _blobs(i)) for i in range(2 * N_PER_MONTH)]
    write_npz_files(root / "DATA", [(2016, 1, 1, jan[:5], maps[:5]), (2016, 1, 2, jan[5:], maps[5:N_PER_MONTH]),
                                    (2016, 2, 1, feb, maps[N_PER_MONTH:])])
    assert track_run.main(["--start", "2016-01", "--end", "2016-02", "--out", str(root / "track"),
                           "--data-dir", str(root / "DATA")]) == 0
    torch.manual_seed(0)
    torch.save({"encoder": CFG, "model": SourceEncoder(CFG).state_dict()}, root / "enc.pt")
    return root


def _args(world: Path, out: Path, *extra: str) -> list[str]:
    return ["--start", "2016-01", "--end", "2016-02", "--tracker-dir", str(world / "track"),
            "--ckpt", str(world / "enc.pt"), "--data-dir", str(world / "DATA"), "--out", str(out),
            "--device", "cpu", "--threshold", "0.01", "--workers", "0", *extra]


def _tracked(world: Path, month: str) -> pd.DataFrame:
    det = pd.read_parquet(world / "track" / month / "detections.parquet")
    return det[det.track_id > 0]


def _digest(out: Path) -> dict[str, str]:
    return {f"{m.name}/{f}": hashlib.sha256((m / f).read_bytes()).hexdigest()
            for m in sorted(out.glob("2016-*")) for f in FILES}


@pytest.mark.unit
def test_every_tracked_cell_gets_exactly_one_node(world, tmp_path):
    out = tmp_path / "nodes"
    assert node_build.main(_args(world, out)) == 0
    for month in ("2016-01", "2016-02"):
        m = open_month(out / month)
        tracked = _tracked(world, month)
        assert len(m.nodes) == len(tracked) > 0
        assert set(zip(m.nodes.timestamp, m.nodes.local_id)) == set(zip(tracked.timestamp, tracked.local_id))
        summary = json.loads((out / month / "month_summary.json").read_text())
        assert summary["nodes"] == len(tracked) and summary["frames"] == N_PER_MONTH
    config = json.loads((out / "run_config.json").read_text())
    assert config["latent"]["dim"] == 40 and config["encoder"]["threshold"] == 0.01


@pytest.mark.unit
def test_output_does_not_depend_on_worker_count(world, tmp_path):
    assert node_build.main(_args(world, tmp_path / "w0")) == 0
    assert node_build.main(_args(world, tmp_path / "w2", "--workers", "2")) == 0  # argparse : la dernière valeur l'emporte
    assert _digest(tmp_path / "w0") == _digest(tmp_path / "w2")


@pytest.mark.unit
def test_resume_skips_done_months_and_redoes_unfinished_ones(world, tmp_path, monkeypatch):
    out = tmp_path / "nodes"
    assert node_build.main(_args(world, out)) == 0
    before = _digest(out)
    (out / "2016-02" / "DONE").unlink()
    built = []
    real = node_build.finish_month
    monkeypatch.setattr(node_build, "finish_month", lambda month, *a, **k: (built.append(month), real(month, *a, **k))[1])
    assert node_build.main(_args(world, out, "--resume")) == 0
    assert built == ["2016-02"] and _digest(out) == before


@pytest.mark.unit
def test_existing_output_needs_resume_or_overwrite(world, tmp_path):
    out = tmp_path / "nodes"
    assert node_build.main(_args(world, out)) == 0
    with pytest.raises(FileExistsError):
        node_build.main(_args(world, out))
    (out / "stray.txt").write_text("x")
    assert node_build.main(_args(world, out, "--overwrite")) == 0
    assert not (out / "stray.txt").exists()


@pytest.mark.unit
@pytest.mark.parametrize("change", [["--threshold", "0.02"], ["--batch-px", "5000"]])
def test_resume_with_a_different_config_is_refused(world, tmp_path, change):
    out = tmp_path / "nodes"
    assert node_build.main(_args(world, out)) == 0
    with pytest.raises(ValueError):
        node_build.main(_args(world, out, "--resume", *change))  # argparse : la dernière valeur l'emporte


@pytest.mark.unit
def test_resume_with_another_checkpoint_is_refused(world, tmp_path):
    out = tmp_path / "nodes"
    assert node_build.main(_args(world, out)) == 0
    torch.manual_seed(1)
    torch.save({"encoder": CFG, "model": SourceEncoder(CFG).state_dict()}, tmp_path / "other.pt")
    args = _args(world, out, "--resume")
    args[args.index("--ckpt") + 1] = str(tmp_path / "other.pt")
    with pytest.raises(ValueError):
        node_build.main(args)


@pytest.mark.unit
def test_resume_with_another_worker_count_is_accepted(world, tmp_path):
    out = tmp_path / "nodes"
    assert node_build.main(_args(world, out)) == 0
    (out / "2016-02" / "DONE").unlink()
    args = _args(world, out, "--resume")
    args[args.index("--workers") + 1] = "1"
    assert node_build.main(args) == 0


@pytest.mark.unit
def test_unfinished_tracker_month_is_refused(world, tmp_path):
    track = tmp_path / "track"
    for month in ("2016-01", "2016-02"):
        (track / month).mkdir(parents=True)
        (track / month / "detections.parquet").write_bytes((world / "track" / month / "detections.parquet").read_bytes())
    (track / "run_config.json").write_text((world / "track" / "run_config.json").read_text())
    (track / "2016-01" / "DONE").write_bytes(b"")
    args = _args(world, tmp_path / "nodes")
    args[args.index("--tracker-dir") + 1] = str(track)
    with pytest.raises(FileNotFoundError):
        node_build.main(args)


@pytest.mark.unit
def test_smoke_report_projects_the_full_run(world, tmp_path):
    report = tmp_path / "smoke.json"
    assert node_build.main(_args(world, tmp_path / "nodes", "--smoke-report", str(report))) == 0
    data = json.loads(report.read_text())
    assert data["frames"] == 2 * N_PER_MONTH and data["nodes"] > 0
    for key in ("frames_per_s", "ms_per_cell_encode", "wait_fraction", "projected_hours_full"):
        assert data[key] >= 0


@pytest.mark.unit
def test_load_nodes_covers_both_months(world, tmp_path):
    out = tmp_path / "nodes"
    assert node_build.main(_args(world, out)) == 0
    nodes = load_nodes(out)
    assert sorted(nodes.month.unique()) == ["2016-01", "2016-02"]
    assert len(nodes) == len(_tracked(world, "2016-01")) + len(_tracked(world, "2016-02"))


@pytest.mark.unit
def test_output_overlapping_an_input_is_refused(world):
    with pytest.raises(SystemExit):
        node_build.main(_args(world, world / "track", "--overwrite"))
    assert (world / "track" / "2016-01" / "DONE").exists()


@pytest.mark.unit
def test_resume_can_extend_the_month_range(world, tmp_path):
    out = tmp_path / "nodes"
    first = _args(world, out)
    first[first.index("--end") + 1] = "2016-01"
    assert node_build.main(first) == 0
    assert node_build.main(_args(world, out, "--resume")) == 0
    assert sorted(p.name for p in out.glob("2016-*")) == ["2016-01", "2016-02"]


@pytest.mark.unit
def test_month_outside_the_time_window_is_skipped(world, tmp_path):
    out = tmp_path / "nodes"
    assert node_build.main(_args(world, out, "--end-time", "2016-01-31T23:30")) == 0
    assert (out / "2016-01" / "DONE").exists() and not (out / "2016-02").exists()


@pytest.mark.unit
def test_unreadable_done_month_is_rebuilt_on_resume(world, tmp_path):
    out = tmp_path / "nodes"
    assert node_build.main(_args(world, out)) == 0
    before = _digest(out)
    (out / "2016-01" / "month_summary.json").write_text("{")
    assert node_build.main(_args(world, out, "--resume")) == 0
    assert _digest(out) == before


@pytest.mark.unit
def test_resume_with_nothing_left_reports_no_projection(world, tmp_path):
    out = tmp_path / "nodes"
    assert node_build.main(_args(world, out)) == 0
    report = tmp_path / "r.json"
    assert node_build.main(_args(world, out, "--resume", "--smoke-report", str(report))) == 0
    data = json.loads(report.read_text())
    assert data["frames"] == 0 and data["projected_hours_full"] is None


@pytest.mark.unit
@pytest.mark.parametrize("bad", [["--start", "2016-13"], ["--start-time", "2016-01-31T23:30+02:00"],
                                 ["--start-time", "2016-02-01T00:30", "--end-time", "2016-02-01T00:00"]])
def test_invalid_arguments_exit_with_usage_error(world, tmp_path, bad):
    with pytest.raises(SystemExit):
        node_build.main(_args(world, tmp_path / "nodes", *bad))
