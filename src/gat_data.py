"""Données d'entraînement du prévisionniste (E9) : statistiques du latent, fenêtres et cibles par origine.

Une fenêtre de `length` cartes commence par `burn_in` cartes de mise en route de l'état des pistes. Chaque carte i
à partir de burn_in − 1 prédit la carte i + 1 (pas appris, phase A) ; les origines j = burn_in − 1, + origin_stride,
… sont en plus déroulées jusqu'à j + horizon (phase B). La cible (j, k) est la carte j + k restreinte aux cellules
qui descendent d'une cellule de j (D38), lue une fois dans le magasin de cibles.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from data_split import SplitConfig
from gat_batch import LatentStats
from node_store import month_dirs, open_month
from seq_windows import WindowConfig, frame_segments, load_frame_times, make_windows
from target_frames import FrameTarget, TargetSource
from window_data import FrameNodes, NodeSource, descent_masks

LATENT_MIN_STD = 1e-3  # en dessous, une dimension du latent est constante (E8 : ~58 sur 120)
MAX_ROWS_PER_MONTH = 50_000
SEED = 0


@dataclass(frozen=True)
class TrainWindowConfig:
    length: int = 18
    burn_in: int = 6
    horizon: int = 3
    origin_stride: int = 4

    def __post_init__(self) -> None:
        if self.horizon < 1 or self.origin_stride < 1 or self.burn_in < 1:
            raise ValueError("horizon, origin_stride et burn_in >= 1 requis")
        if self.burn_in - 1 + self.horizon > self.length - 1:
            raise ValueError(f"fenêtre trop courte : burn_in − 1 + horizon <= length − 1 requis ({self})")

    @property
    def stride(self) -> int:
        return self.windows().stride

    def windows(self) -> WindowConfig:
        return WindowConfig(length=self.length, burn_in=self.burn_in)

    def origins(self) -> range:
        """Origines déroulées jusqu'à l'horizon (la dernière cible reste dans la fenêtre)."""
        return range(self.burn_in - 1, self.length - self.horizon, self.origin_stride)


@dataclass(frozen=True, eq=False)
class WindowSample:
    frames: list[FrameNodes]
    targets: dict[tuple[int, int], FrameTarget]  # (origine, horizon) -> cible


def latent_stats(nodes_dir: Path, keep_day: Callable[[date], bool], max_rows: int = MAX_ROWS_PER_MONTH,
                 seed: int = SEED) -> tuple[np.ndarray, LatentStats]:
    """(dimensions retenues, statistiques) du latent sur un échantillon des nœuds des jours gardés."""
    rng = np.random.default_rng(seed)
    parts = []
    for month_dir in month_dirs(nodes_dir):
        month = open_month(month_dir)
        days = pd.to_datetime(month.nodes.timestamp).dt.date
        rows = np.flatnonzero(np.fromiter((keep_day(d) for d in days), dtype=bool, count=len(days)))
        if len(rows) > max_rows:
            rows = np.sort(rng.choice(rows, max_rows, replace=False))
        if len(rows):
            parts.append(np.asarray(month.latent[rows], dtype=np.float64))
    if not parts:
        raise ValueError(f"aucun nœud des jours retenus dans {nodes_dir}")
    latent = np.concatenate(parts)
    std = latent.std(0)
    dims = np.flatnonzero(std >= LATENT_MIN_STD)
    if not len(dims):
        raise ValueError("aucune dimension du latent ne varie")
    return dims, LatentStats(mean=latent.mean(0)[dims].astype(np.float32), std=std[dims].astype(np.float32))


def train_windows(target_root: Path, split: str, wcfg: TrainWindowConfig, excluded: frozenset) -> pd.DataFrame:
    """Fenêtres du split (dans un bloc de 3 jours, sans trou de temps), triées par début."""
    segments = frame_segments(load_frame_times(target_root), SplitConfig(), excluded)
    return make_windows(segments[segments.split == split], wcfg.windows())


def load_sample(nodes: NodeSource, targets: TargetSource, start: pd.Timestamp, wcfg: TrainWindowConfig) -> WindowSample:
    """Cartes de la fenêtre et cibles de chaque pas appris et de chaque origine déroulée."""
    frames = nodes.window(pd.Timestamp(start), wcfg.length)
    tracks = [f.track_id for f in frames]
    links = [(f.link_child, f.link_parent, f.link_share) for f in frames]
    origins = set(wcfg.origins())
    out: dict[tuple[int, int], FrameTarget] = {}
    for j in range(wcfg.burn_in - 1, wcfg.length - 1):
        k_max = wcfg.horizon if j in origins else 1
        for k, keep in enumerate(descent_masks(tracks, links, j, k_max), start=1):
            out[(j, k)] = targets.frame(frames[j + k].t, keep)
    return WindowSample(frames=frames, targets=out)
