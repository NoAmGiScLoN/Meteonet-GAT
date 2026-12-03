"""Fenêtres d'entraînement du prévisionniste (E9) : suites de cartes consécutives à 5 min, dans un seul bloc.

Les splits reprennent les blocs de 3 jours de l'encodeur E7 (data_split) : l'encodeur a vu ses blocs train, une
autre partition mettrait dans le test du prévisionniste des cellules vues par l'encodeur. Un segment est une suite
maximale de cartes espacées d'exactement un pas, d'un même bloc et d'un même split (les jours exclus du benchmark E5
forment leur propre split « excluded ») ; une carte manquante ou un bord de bloc coupe le segment. Une fenêtre de
`length` cartes commence par `burn_in` cartes sans perte (mise en route de l'état des pistes) ; les fenêtres d'un
segment se suivent au pas length − burn_in, chaque cible apparaît donc une seule fois.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from data_split import SplitConfig, block_of, split_of
from target_store import FRAMES, month_dirs

STEP_NS = 5 * 60 * 10 ** 9
SEGMENT_COLUMNS = ["split", "block", "start", "end", "n_frames"]
WINDOW_COLUMNS = ["split", "block", "start", "n_frames"]


@dataclass(frozen=True)
class WindowConfig:
    length: int = 18
    burn_in: int = 6

    def __post_init__(self) -> None:
        if not 0 <= self.burn_in < self.length:
            raise ValueError(f"0 <= burn_in < length requis (reçu burn_in={self.burn_in}, length={self.length})")

    @property
    def stride(self) -> int:
        return self.length - self.burn_in


def frame_segments(stamps: np.ndarray, cfg: SplitConfig, excluded: frozenset[date]) -> pd.DataFrame:
    """Segments (split, block, start, end, n_frames) des instants donnés (triés, strictement croissants)."""
    t = pd.to_datetime(np.asarray(stamps)).to_numpy().astype("datetime64[ns]")
    if len(t) == 0:
        return pd.DataFrame({c: pd.Series(dtype=d) for c, d in zip(
            SEGMENT_COLUMNS, ("object", "int64", "datetime64[ns]", "datetime64[ns]", "int64"))})
    ns = t.astype(np.int64)
    if (np.diff(ns) <= 0).any():
        raise ValueError("instants non strictement croissants")
    days = t.astype("datetime64[D]")
    unique_days, inverse = np.unique(days, return_inverse=True)
    as_dates = [d.astype(object) for d in unique_days]
    day_block = np.array([block_of(d, cfg) for d in as_dates], dtype=np.int64)
    day_split = np.array([split_of(d, cfg, excluded) for d in as_dates], dtype=object)
    block, split = day_block[inverse], day_split[inverse]
    cut = np.ones(len(t), dtype=bool)
    cut[1:] = (np.diff(ns) != STEP_NS) | (block[1:] != block[:-1]) | (split[1:] != split[:-1])
    starts = np.flatnonzero(cut)
    ends = np.append(starts[1:], len(t)) - 1
    return pd.DataFrame({"split": split[starts], "block": block[starts], "start": t[starts], "end": t[ends],
                         "n_frames": (ends - starts + 1).astype(np.int64)})


def make_windows(segments: pd.DataFrame, wcfg: WindowConfig) -> pd.DataFrame:
    """Fenêtres de wcfg.length cartes au pas wcfg.stride dans chaque segment ; la fin trop courte est laissée."""
    rows = []
    for seg in segments.itertuples(index=False):
        n_windows = 0 if seg.n_frames < wcfg.length else (seg.n_frames - wcfg.length) // wcfg.stride + 1
        for k in range(n_windows):
            start = pd.Timestamp(seg.start) + pd.Timedelta(k * wcfg.stride * STEP_NS, "ns")
            rows.append((seg.split, int(seg.block), start, wcfg.length))
    table = pd.DataFrame(rows, columns=WINDOW_COLUMNS)
    return table.astype({"block": "int64", "n_frames": "int64", "start": "datetime64[ns]"}).sort_values(
        "start", ignore_index=True)


def load_frame_times(target_root: Path, months: Sequence[str] | None = None) -> np.ndarray:
    """Instants de toutes les cartes lues (frames.parquet des mois terminés du magasin de cibles), triés."""
    dirs = {d.name: d for d in month_dirs(target_root)}
    wanted = sorted(dirs) if months is None else list(months)
    missing = [m for m in wanted if m not in dirs]
    if missing:
        raise FileNotFoundError(f"mois absents ou inachevés dans {target_root} : {missing}")
    parts = [pd.read_parquet(dirs[m] / FRAMES, columns=["timestamp"]).timestamp.to_numpy() for m in wanted]
    return np.sort(np.concatenate(parts)) if parts else np.zeros(0, dtype="datetime64[ns]")
