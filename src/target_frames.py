"""Cibles denses du prévisionniste (E9) depuis le magasin de cibles : taux observé et pixels pris en compte.

Pour une carte t et un masque `keep` sur ses cellules suivies (ordre de nodes.parquet) : les cellules gardées
portent leur taux (brut × 12 / 100 mm/h), les cellules non gardées (nées dans la fenêtre, donc imprévisibles) sont
ignorées, comme les cellules non suivies et les pixels manquants ; tout le reste vaut 0 (pas de pluie), si bien
qu'une cellule prédite là où rien n'est observé (cellule morte) est pénalisée.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from target_store import TargetMonth, open_month

RAW_TO_MM_H = 12 / 100


@dataclass(frozen=True, eq=False)
class FrameTarget:
    rate: np.ndarray  # float32 (H, W), mm/h
    valid: np.ndarray  # bool (H, W)
    cell_windows: tuple[tuple[int, int, np.ndarray], ...]  # (y0, x0, masque) des cellules gardées


@dataclass(frozen=True, eq=False)
class _Month:
    store: TargetMonth
    frame_index: dict[int, int]  # instant ns -> ligne de frames.parquet
    cell_rows: dict[int, tuple[int, int]]  # instant ns -> (début, fin) des cellules
    cols: dict[str, np.ndarray]  # colonnes de cells.parquet en numpy (accès rapide)


def _load(month_dir: Path) -> _Month:
    m = open_month(month_dir)
    stamps = m.frames.timestamp.to_numpy().astype("datetime64[ns]").astype(np.int64)
    cell_t = m.cells.timestamp.to_numpy().astype("datetime64[ns]").astype(np.int64)
    keys, starts = np.unique(cell_t, return_index=True)
    ends = np.append(starts[1:], len(cell_t))
    cols = {c: m.cells[c].to_numpy().astype(np.int64)
            for c in ("y0", "x0", "h", "w", "area_px", "bit_offset", "val_offset")}
    return _Month(store=m, frame_index={int(t): j for j, t in enumerate(stamps)},
                  cell_rows={int(k): (int(s), int(e)) for k, s, e in zip(keys, starts, ends)}, cols=cols)


def _cell(mo: _Month, i: int) -> tuple[int, int, np.ndarray, np.ndarray]:
    c = mo.cols
    h, w, area, bo, vo = (int(c[k][i]) for k in ("h", "w", "area_px", "bit_offset", "val_offset"))
    mask = np.unpackbits(mo.store.bits[bo:bo + (h * w + 7) // 8], count=h * w).astype(bool).reshape(h, w)
    return int(c["y0"][i]), int(c["x0"][i]), mask, np.asarray(mo.store.values[vo:vo + area])


@dataclass(frozen=True, eq=False)
class _Decoded:
    """Carte décodée une fois : pixels pris en compte avant le choix des cellules, puis chaque cellule suivie."""
    base_valid: np.ndarray  # bool (H, W) : ni manquant ni cellule non suivie
    cells: tuple[tuple[int, int, np.ndarray, np.ndarray], ...]  # (y0, x0, masque, taux mm/h des pixels du masque)


class TargetSource:
    """Lecture des cibles par carte depuis le magasin E9 ; garde au plus max_months mois ouverts et les
    max_frames dernières cartes décodées (une même carte sert à plusieurs origines et horizons)."""

    def __init__(self, root: Path, max_months: int = 8, max_frames: int = 64) -> None:
        if max_months < 1 or max_frames < 1:
            raise ValueError("max_months >= 1 et max_frames >= 1 requis")
        self.root = Path(root)
        self.max_months, self.max_frames = max_months, max_frames
        self._months: OrderedDict[str, _Month] = OrderedDict()
        self._frames: OrderedDict[int, _Decoded] = OrderedDict()

    def _month(self, month: str) -> _Month:
        if month in self._months:
            self._months.move_to_end(month)
            return self._months[month]
        loaded = _load(self.root / month)
        self._months[month] = loaded
        if len(self._months) > self.max_months:
            self._months.popitem(last=False)
        return loaded

    def _decoded(self, t: pd.Timestamp) -> _Decoded:
        key = int(t.value)
        if key in self._frames:
            self._frames.move_to_end(key)
            return self._frames[key]
        mo = self._month(f"{t:%Y-%m}")
        j = mo.frame_index.get(key)
        if j is None:
            raise KeyError(f"carte {t} absente du magasin de cibles")
        H, W = mo.store.frame_hw
        base = ~mo.store.frame_missing(j)  # tableau neuf et contigu
        base.reshape(-1)[mo.store.frame_untracked(j)] = False
        start, end = mo.cell_rows.get(key, (0, 0))
        cells = []
        for i in range(start, end):
            y0, x0, mask, values = _cell(mo, i)
            if y0 < 0 or x0 < 0 or y0 + mask.shape[0] > H or x0 + mask.shape[1] > W:
                raise ValueError(f"{t} : fenêtre de cellule hors de la carte ({y0}, {x0}, {mask.shape})")
            cells.append((y0, x0, mask, values.astype(np.float32) * np.float32(RAW_TO_MM_H)))
        decoded = _Decoded(base_valid=base, cells=tuple(cells))
        self._frames[key] = decoded
        if len(self._frames) > self.max_frames:
            self._frames.popitem(last=False)
        return decoded

    def frame(self, t: pd.Timestamp, keep: np.ndarray) -> FrameTarget:
        """Cible de la carte t ; keep (bool, une valeur par cellule suivie de la carte, ordre de nodes.parquet)."""
        d = self._decoded(pd.Timestamp(t))
        keep = np.asarray(keep, dtype=bool)
        if keep.shape != (len(d.cells),):
            raise ValueError(f"keep de forme {keep.shape} pour {len(d.cells)} cellules à {t}")
        rate = np.zeros(d.base_valid.shape, dtype=np.float32)
        valid = d.base_valid.copy()
        windows = []
        for (y0, x0, mask, values), kept in zip(d.cells, keep.tolist()):
            h, w = mask.shape
            if kept:
                window = rate[y0:y0 + h, x0:x0 + w]  # vue : l'affectation écrit dans rate
                window[mask] = values
                windows.append((y0, x0, mask))
            else:
                valid[y0:y0 + h, x0:x0 + w][mask] = False
        return FrameTarget(rate=rate, valid=valid, cell_windows=tuple(windows))
