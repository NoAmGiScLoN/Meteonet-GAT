"""Monde synthétique du prévisionniste : tracker, nœuds E8 et magasin de cibles sur N_FRAMES cartes d'un jour."""
from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path

import torch

import node_build
import target_build
import track_run
from data_split import SplitConfig, split_of
from source_encoder import EncoderConfig, SourceEncoder
from tracking_synth import DEFAULT_SHAPE, rain_frame, write_npz_files

DAY = date(2016, 1, 10)
N_FRAMES = 14
SPLIT = split_of(DAY, SplitConfig(), frozenset())


def blobs(i: int) -> list[tuple]:
    """Une cellule qui avance de 2 px par pas, une qui descend de 1 px, une fixe."""
    return [(30, 10 + 2 * i, 6, 6, 60), (12 + i, 60, 3, 3.5, 50), (45, 40, 9, 12, 80)]


def build_world(root: Path) -> Path:
    """Écrit DATA/, track/, enc.pt, nodes/ et targets/ sous root."""
    times = [datetime.combine(DAY, datetime.min.time()) + timedelta(hours=6, minutes=5 * i)
             for i in range(N_FRAMES)]
    write_npz_files(root / "DATA", [(2016, 1, 1, times, [rain_frame(DEFAULT_SHAPE, blobs(i))
                                                          for i in range(N_FRAMES)])])
    assert track_run.main(["--start", "2016-01", "--end", "2016-01", "--out", str(root / "track"),
                           "--data-dir", str(root / "DATA")]) == 0
    cfg = EncoderConfig(base_ch=8, depth=2, cap=8)
    torch.manual_seed(0)
    torch.save({"encoder": cfg, "model": SourceEncoder(cfg).state_dict()}, root / "enc.pt")
    common = ["--start", "2016-01", "--end", "2016-01", "--tracker-dir", str(root / "track"),
              "--data-dir", str(root / "DATA"), "--workers", "0"]
    assert node_build.main(common + ["--ckpt", str(root / "enc.pt"), "--out", str(root / "nodes"),
                                     "--device", "cpu", "--threshold", "0.01"]) == 0
    assert target_build.main(common + ["--nodes-dir", str(root / "nodes"), "--out", str(root / "targets")]) == 0
    return root
