"""Plongements des cellules (E10) : passe continue du prévisionniste sur tout l'enregistrement."""
import dataclasses
import json

import numpy as np
import pandas as pd
import pytest
import torch

import embed_stream
from gat_data import NodeSource, TrainWindowConfig, latent_stats
from gat_model import Forecaster, ModelConfig
from gat_rollout import run_window
from gat_world import N_FRAMES, build_world
from node_store import open_month

CPU = torch.device("cpu")
MONTH = "2016-01"


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return build_world(tmp_path_factory.mktemp("monde"))


def _model(world, order="after"):
    dims, stats = latent_stats(world / "nodes", keep_day=lambda day: True)
    cfg = ModelConfig(latent_dim=len(dims), d_model=16, src_hidden=8, heads=2, radius_px=40.0, gat_order=order)
    torch.manual_seed(0)
    model = Forecaster(cfg).eval()
    with torch.no_grad():
        for p in model.parameters():
            if not p.abs().sum():
                p.normal_(std=0.1)
    return model, dims, stats


def _times(world):
    source_dims = latent_stats(world / "nodes", keep_day=lambda day: True)[0]
    return NodeSource(world / "nodes", world / "track", source_dims).timestamps(MONTH)


def _stream(world, model, dims, stats, times):
    source = NodeSource(world / "nodes", world / "track", dims)
    with torch.no_grad():
        return list(embed_stream.stream_steps(model, source, times, stats, CPU))


@pytest.mark.unit
@pytest.mark.parametrize("order", ["after", "sandwich"])
def test_stream_gives_the_one_step_outputs_of_a_window_over_the_same_frames(world, order):
    # Arrange
    model, dims, stats = _model(world, order)
    times = _times(world)
    assert len(times) == N_FRAMES
    source = NodeSource(world / "nodes", world / "track", dims)
    wcfg = TrainWindowConfig(length=N_FRAMES, burn_in=1, horizon=1, origin_stride=1)
    emitted = []
    with torch.no_grad():
        run_window(model, [source.window(times[0], N_FRAMES)], wcfg, stats, CPU,
                   lambda s, k, o, h: emitted.append((o, s)), rollout=False, recompute=False)
    # Act
    steps = _stream(world, model, dims, stats, times)
    # Assert
    assert len(steps) == N_FRAMES
    for origin, sources in emitted:
        step = steps[origin]
        assert step.frame.t == times[origin]
        assert torch.allclose(step.out.sources, sources, atol=1e-6)


@pytest.mark.unit
def test_a_gap_longer_than_fifteen_minutes_restarts_the_memory(world):
    # Arrange
    model, dims, stats = _model(world)
    times = _times(world)
    long_gap = list(times[:5]) + list(times[9:])  # 25 min sans carte
    short_gap = list(times[:5]) + list(times[7:])  # 15 min sans carte
    # Act
    fresh = _stream(world, model, dims, stats, times[9:])[0].out
    after_long = _stream(world, model, dims, stats, long_gap)[5].out
    fresh_short = _stream(world, model, dims, stats, times[7:])[0].out
    after_short = _stream(world, model, dims, stats, short_gap)[5].out
    # Assert
    assert torch.equal(after_long.state, fresh.state)
    assert not torch.allclose(after_short.state, fresh_short.state)
    short = _stream(world, model, dims, stats, short_gap)[5]
    assert (short.weight[0, :len(short.frame.rows)] > 0).any()  # parents vus 15 min plus tôt


def _args(world, out, *extra):
    return ["--checkpoint", str(world / "best.pt"), "--nodes", str(world / "nodes"), "--tracker", str(world / "track"),
            "--out", str(out), "--start", MONTH, "--end", MONTH, "--device", "cpu", *extra]


@pytest.fixture(scope="module")
def checkpoint(world):
    model, dims, stats = _model(world, "sandwich")
    torch.save({"model": model.state_dict(), "step": 0, "best_val": 1.0, "model_cfg": dataclasses.asdict(model.cfg),
                "latent_dims": dims, "latent_mean": stats.mean, "latent_std": stats.std}, world / "best.pt")
    return model


@pytest.mark.unit
def test_cli_writes_embeddings_row_aligned_with_the_nodes(world, tmp_path, checkpoint):
    # Arrange
    out = tmp_path / "emb"
    # Act
    assert embed_stream.main(_args(world, out)) == 0
    # Assert
    month = out / MONTH
    nodes = open_month(world / "nodes" / MONTH).nodes
    z, h = np.load(month / "z.npy"), np.load(month / "h.npy")
    age, weight = np.load(month / "age.npy"), np.load(month / "inherit_weight.npy")
    assert z.shape == (len(nodes), 16) and h.shape == (len(nodes), 32) and z.dtype == h.dtype == np.float16
    assert len(age) == len(weight) == len(nodes) and np.isfinite(z.astype(np.float32)).all()
    assert (month / "DONE").is_file() and json.loads((month / "month_summary.json").read_text())["n_nodes"] == len(nodes)
    # Assert : l'âge compte les cartes depuis la première détection de la piste par le tracker ; une naissance hérite
    # de 0
    det = pd.read_parquet(world / "track" / MONTH / "detections.parquet", columns=["track_id", "timestamp"])
    first = nodes.track_id.map(det.groupby("track_id").timestamp.min())
    expected = ((nodes.timestamp - first) / pd.Timedelta(minutes=5)).to_numpy()
    assert np.array_equal(age, expected.astype(age.dtype))
    assert (weight[age == 0] == 0).all() and (weight[age > 0] > 0).all() and (age >= 0).all()
    # Assert : z est l'état donné au décodeur pour chaque nœud
    times = _times(world)
    steps = _stream(world, checkpoint, *_model(world, "sandwich")[1:], times)
    step = steps[3]
    rows = step.frame.rows
    assert np.allclose(z[rows], step.out.state[0, :len(rows)].numpy().astype(np.float16), atol=1e-3)


@pytest.mark.unit
def test_cli_resume_skips_finished_months_and_refuses_a_rerun_without_flags(world, tmp_path, checkpoint):
    # Arrange
    out = tmp_path / "emb"
    assert embed_stream.main(_args(world, out)) == 0
    stamp = (out / MONTH / "z.npy").stat().st_mtime_ns
    # Act / Assert
    with pytest.raises(FileExistsError):
        embed_stream.main(_args(world, out))
    assert embed_stream.main(_args(world, out, "--resume")) == 0
    assert (out / MONTH / "z.npy").stat().st_mtime_ns == stamp
    assert embed_stream.main(_args(world, out, "--overwrite")) == 0


@pytest.mark.unit
def test_warm_up_takes_the_end_of_the_previous_month_when_it_exists(world):
    # Arrange
    _, dims, _ = _model(world)
    source = NodeSource(world / "nodes", world / "track", dims)
    # Act : le mois précédent (2015-12) n'existe pas ; le mois suivant reprend la fin de janvier
    january = embed_stream.month_times(source, MONTH, warmup=pd.Timedelta(hours=2))
    february = embed_stream.month_times(source, "2016-02", warmup=pd.Timedelta(days=40))
    # Assert
    assert january.warmup.empty and len(january.month) == N_FRAMES
    assert list(february.warmup) == list(january.month) and february.month.empty


@pytest.mark.unit
def test_pruning_the_memory_does_not_change_the_embeddings(world, monkeypatch):
    # Arrange
    model, dims, stats = _model(world)
    times = _times(world)
    pruned = _stream(world, model, dims, stats, times)
    monkeypatch.setattr(embed_stream, "PRUNE_EVERY", 10 ** 9)
    # Act
    kept = _stream(world, model, dims, stats, times)
    # Assert
    for a, b in zip(pruned, kept):
        assert torch.allclose(a.out.state, b.out.state, atol=1e-6)


@pytest.mark.unit
def test_non_finite_embeddings_are_refused_before_writing(world, tmp_path, checkpoint, monkeypatch):
    # Arrange : un état hors de la plage du float16
    real = embed_stream.stream_steps

    def huge(*args, **kwargs):
        for step in real(*args, **kwargs):
            yield dataclasses.replace(step, out=dataclasses.replace(step.out, state=step.out.state * 1e6))

    monkeypatch.setattr(embed_stream, "stream_steps", huge)
    out = tmp_path / "emb"
    # Act / Assert
    with pytest.raises(ValueError, match="float16"):
        embed_stream.main(_args(world, out))
    assert not (out / MONTH / "DONE").exists()


@pytest.mark.unit
def test_resume_with_another_checkpoint_or_warm_up_is_refused(world, tmp_path, checkpoint):
    # Arrange
    out = tmp_path / "emb"
    assert embed_stream.main(_args(world, out)) == 0
    other = tmp_path / "other.pt"
    ck = torch.load(world / "best.pt", weights_only=False)
    ck["model"] = {k: v + 1 for k, v in ck["model"].items()}
    torch.save(ck, other)
    # Act / Assert
    with pytest.raises(ValueError):
        embed_stream.main(_args(world, out, "--resume", "--warmup-min", "30"))
    with pytest.raises(ValueError):
        args = _args(world, out, "--resume")
        args[args.index("--checkpoint") + 1] = str(other)
        embed_stream.main(args)
