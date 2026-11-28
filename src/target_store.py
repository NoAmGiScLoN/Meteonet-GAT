"""Magasin des cibles radar du prévisionniste (E9), un dossier par mois, aligné ligne à ligne sur le jeu de nœuds.

La perte en espace image compare la carte prédite à t+1 aux cellules suivies observées à t+1 ; les cartes npz
(2,55 Go par fichier) ne peuvent pas être relues à l'entraînement, d'où ce magasin construit une fois.

<racine>/<aaaa-mm>/ :
  cells.parquet       une ligne par cellule suivie, mêmes clés et fenêtres que nodes.parquet (timestamp, local_id,
                      track_id, area_px, y0, x0, h, w) + bit_offset, val_offset ; trié (timestamp, local_id)
  cell_bits.npy       uint8 : masque de chaque fenêtre h×w (np.packbits, ordre ligne), concaténés
  cell_values.npy     int16 : valeurs brutes des pixels de la cellule, dans l'ordre ligne du masque
  frames.parquet      une ligne par carte lue : timestamp, ref, xor_offset, n_xor, untracked_offset, n_untracked
  missing_ref.npy     bool (R, H, W) : masques de pixels manquants de référence (un par fichier npz)
  missing_xor.npy     int32 : indices plats où le masque d'une carte diffère de sa référence
  untracked.npy       int32 : indices plats des pixels des cellules non suivies (track_id = 0)
  month_summary.json, DONE (écrit en dernier)
Valeurs brutes MeteoNet : taux (mm/h) = brut × 12 / 100.
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import NoReturn

import numpy as np
import pandas as pd

from atomic_io import atomic_npy, atomic_parquet, atomic_write_bytes, fsync_dir
from cell_delimitation import MISSING, THRESHOLD_RAW, segment
from cell_join import crop_tracked

TARGET_FORMAT = 1
CELLS, BITS, VALUES, FRAMES = "cells.parquet", "cell_bits.npy", "cell_values.npy", "frames.parquet"
MISS_REF, MISS_XOR, UNTRACKED = "missing_ref.npy", "missing_xor.npy", "untracked.npy"
SUMMARY, DONE = "month_summary.json", "DONE"
KEY_COLUMNS = ["timestamp", "local_id", "track_id", "area_px", "y0", "x0", "h", "w"]
CELL_DTYPES = {"timestamp": "datetime64[ns]", "local_id": "int64", "track_id": "int64", "area_px": "int64",
               "y0": "int32", "x0": "int32", "h": "int32", "w": "int32", "bit_offset": "int64", "val_offset": "int64"}
FRAME_DTYPES = {"timestamp": "datetime64[ns]", "ref": "int32", "xor_offset": "int64", "n_xor": "int64",
                "untracked_offset": "int64", "n_untracked": "int64"}
_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)  # 1 octet par octet de masque
_NO_MASK = np.zeros((0, 0), dtype=bool)  # masque libéré après réduction aux écarts (assemble)


class TargetValidationError(ValueError):
    """Mois du magasin de cibles incohérent (avec le jeu de nœuds ou avec lui-même)."""


def _fail(message: str) -> NoReturn:
    raise TargetValidationError(message)


@dataclass(frozen=True, eq=False)
class FramePart:
    """Cibles d'une carte : cellules suivies (fenêtres, masques, valeurs), non suivies, pixels manquants."""
    t_ns: np.ndarray  # int64, un par cellule (même instant)
    local_id: np.ndarray
    track_id: np.ndarray
    area: np.ndarray
    y0: np.ndarray
    x0: np.ndarray
    h: np.ndarray
    w: np.ndarray
    bits: tuple[np.ndarray, ...]  # uint8 par cellule
    values: tuple[np.ndarray, ...]  # int16 par cellule
    frame_t_ns: int
    untracked: np.ndarray  # int32
    missing: np.ndarray  # bool (H, W)


@dataclass(frozen=True, eq=False)
class TargetMonth:
    cells: pd.DataFrame
    bits: np.ndarray
    values: np.ndarray
    frames: pd.DataFrame
    missing_ref: np.ndarray
    missing_xor: np.ndarray
    untracked: np.ndarray

    @property
    def frame_hw(self) -> tuple[int, int]:
        return int(self.missing_ref.shape[1]), int(self.missing_ref.shape[2])

    def cell_crop(self, i: int) -> tuple[int, int, np.ndarray, np.ndarray]:
        """(y0, x0, masque bool (h, w), brut int16 (h, w) nul hors cellule) de la cellule i."""
        row = self.cells.iloc[i]
        h, w, area = int(row.h), int(row.w), int(row.area_px)
        start = int(row.bit_offset)
        mask = np.unpackbits(self.bits[start:start + _nbytes(h * w)], count=h * w).astype(bool).reshape(h, w)
        raw = np.zeros((h, w), dtype=np.int16)
        raw[mask] = self.values[int(row.val_offset):int(row.val_offset) + area]
        return int(row.y0), int(row.x0), mask, raw

    def frame_missing(self, j: int) -> np.ndarray:
        """Masque bool (H, W) des pixels manquants de la carte j."""
        row = self.frames.iloc[j]
        mask = self.missing_ref[int(row.ref)].copy().ravel()
        flip = self.missing_xor[int(row.xor_offset):int(row.xor_offset) + int(row.n_xor)]
        mask[flip] = ~mask[flip]
        return mask.reshape(self.frame_hw)

    def frame_untracked(self, j: int) -> np.ndarray:
        """Indices plats des pixels des cellules non suivies de la carte j."""
        row = self.frames.iloc[j]
        return self.untracked[int(row.untracked_offset):int(row.untracked_offset) + int(row.n_untracked)]


def _nbytes(n_bits: int | np.ndarray) -> int | np.ndarray:
    return (n_bits + 7) // 8


def _offsets(sizes: np.ndarray) -> np.ndarray:
    return np.cumsum(sizes, dtype=np.int64) - sizes


def frame_part(R: np.ndarray, t: datetime, ids: np.ndarray, tracks: np.ndarray, areas: np.ndarray,
               cy: np.ndarray, cx: np.ndarray) -> FramePart:
    """Cibles d'une carte : une segmentation, jointure au tracker (crop_tracked : NodeJoinError en cas d'écart)."""
    labels, n, _ = segment(R)
    crops = crop_tracked(R, t, ids, tracks, areas, cy, cx, seg=(labels, n))
    untracked = np.flatnonzero((labels > 0) & ~np.isin(labels, np.asarray(ids)))

    def col(values) -> np.ndarray:
        return np.array(list(values), dtype=np.int64)

    t_ns = pd.Timestamp(t).value
    return FramePart(t_ns=np.full(len(crops), t_ns, dtype=np.int64), local_id=col(c.local_id for c in crops),
                     track_id=col(c.track_id for c in crops), area=col(c.area for c in crops),
                     y0=col(c.y0 for c in crops), x0=col(c.x0 for c in crops),
                     h=col(c.raw.shape[0] for c in crops), w=col(c.raw.shape[1] for c in crops),
                     bits=tuple(np.packbits(c.cell_mask.ravel()) for c in crops),
                     values=tuple(c.raw[c.cell_mask].astype(np.int16) for c in crops),
                     frame_t_ns=t_ns, untracked=untracked.astype(np.int32), missing=R == MISSING)


def _cells_table(parts: Sequence[FramePart]) -> pd.DataFrame:
    def cat(name: str) -> np.ndarray:
        return np.concatenate([getattr(p, name) for p in parts]) if parts else np.zeros(0, np.int64)

    h, w, area = cat("h"), cat("w"), cat("area")
    table = pd.DataFrame({"timestamp": pd.to_datetime(cat("t_ns")), "local_id": cat("local_id"),
                          "track_id": cat("track_id"), "area_px": area, "y0": cat("y0"), "x0": cat("x0"),
                          "h": h, "w": w, "bit_offset": _offsets(_nbytes(h * w)), "val_offset": _offsets(area)})
    return table.astype(CELL_DTYPES)


def assemble(parts: Iterable[FramePart], frame_hw: tuple[int, int]) -> TargetMonth:
    """Cibles de cartes successives (un fichier npz) ; référence des pixels manquants = première carte.
    Consomme parts en flux : le masque complet de chaque carte est réduit à ses écarts dès sa lecture."""
    ref, xor, light = None, [], []
    for p in parts:
        flat = p.missing.ravel()
        if ref is None:
            ref = flat.copy()
        xor.append(np.flatnonzero(flat ^ ref).astype(np.int32))
        light.append(replace(p, missing=_NO_MASK))
    parts = light
    n_xor = np.array([len(x) for x in xor], dtype=np.int64)
    n_untracked = np.array([len(p.untracked) for p in parts], dtype=np.int64)
    frames = pd.DataFrame({"timestamp": pd.to_datetime(np.array([p.frame_t_ns for p in parts], dtype=np.int64)),
                           "ref": np.zeros(len(parts), np.int32), "xor_offset": _offsets(n_xor), "n_xor": n_xor,
                           "untracked_offset": _offsets(n_untracked), "n_untracked": n_untracked})
    return TargetMonth(
        cells=_cells_table(parts),
        bits=_concat([b for p in parts for b in p.bits], np.uint8),
        values=_concat([v for p in parts for v in p.values], np.int16),
        frames=frames.astype(FRAME_DTYPES),
        missing_ref=(ref.reshape(1, *frame_hw) if ref is not None else np.zeros((0, *frame_hw), dtype=bool)),
        missing_xor=_concat(xor, np.int32), untracked=_concat([p.untracked for p in parts], np.int32))


def _concat(arrays: Sequence[np.ndarray], dtype) -> np.ndarray:
    return np.concatenate(arrays).astype(dtype, copy=False) if len(arrays) else np.zeros(0, dtype)


def concat_months(chunks: Sequence[TargetMonth], frame_hw: tuple[int, int]) -> TargetMonth:
    """Concatène des morceaux (un par fichier npz, dans l'ordre chronologique) ; offsets et références décalés."""
    if not chunks:
        return assemble([], frame_hw)
    shapes = {c.frame_hw for c in chunks}
    if shapes != {tuple(frame_hw)}:
        _fail(f"morceaux de tailles de carte différentes : {sorted(shapes)} (attendu {tuple(frame_hw)})")
    cells, frames = [], []
    n_bits = n_vals = n_xor = n_untr = n_ref = 0
    for c in chunks:
        cells.append(c.cells.assign(bit_offset=c.cells.bit_offset + n_bits, val_offset=c.cells.val_offset + n_vals))
        frames.append(c.frames.assign(ref=c.frames.ref + n_ref, xor_offset=c.frames.xor_offset + n_xor,
                                      untracked_offset=c.frames.untracked_offset + n_untr))
        n_bits, n_vals, n_xor = n_bits + len(c.bits), n_vals + len(c.values), n_xor + len(c.missing_xor)
        n_untr, n_ref = n_untr + len(c.untracked), n_ref + len(c.missing_ref)
    return TargetMonth(cells=pd.concat(cells, ignore_index=True).astype(CELL_DTYPES),
                       bits=_concat([c.bits for c in chunks], np.uint8),
                       values=_concat([c.values for c in chunks], np.int16),
                       frames=pd.concat(frames, ignore_index=True).astype(FRAME_DTYPES),
                       missing_ref=np.concatenate([c.missing_ref for c in chunks]),
                       missing_xor=_concat([c.missing_xor for c in chunks], np.int32),
                       untracked=_concat([c.untracked for c in chunks], np.int32))


def _check_layout(m: TargetMonth, frame_hw: tuple[int, int]) -> None:
    c, f = m.cells, m.frames
    h, w, area = (c[k].to_numpy().astype(np.int64) for k in ("h", "w", "area_px"))
    nbytes = _nbytes(h * w)
    if not (np.array_equal(c.bit_offset.to_numpy(), _offsets(nbytes)) and len(m.bits) == int(nbytes.sum())):
        _fail("bit_offset incohérent avec les fenêtres")
    if not (np.array_equal(c.val_offset.to_numpy(), _offsets(area)) and len(m.values) == int(area.sum())):
        _fail("val_offset incohérent avec les aires")
    if m.missing_ref.ndim != 3 or m.missing_ref.shape[1:] != tuple(frame_hw) or m.missing_ref.dtype != bool:
        _fail(f"missing_ref {m.missing_ref.shape} {m.missing_ref.dtype} pour une carte {frame_hw}")
    n_xor, n_untr = f.n_xor.to_numpy(), f.n_untracked.to_numpy()
    if not (np.array_equal(f.xor_offset.to_numpy(), _offsets(n_xor)) and len(m.missing_xor) == int(n_xor.sum())
            and np.array_equal(f.untracked_offset.to_numpy(), _offsets(n_untr))
            and len(m.untracked) == int(n_untr.sum())):
        _fail("offsets des cartes incohérents")
    refs = f.ref.to_numpy()
    if len(refs) and (refs.min() < 0 or refs.max() >= len(m.missing_ref)):
        _fail("référence de pixels manquants inconnue")
    size = frame_hw[0] * frame_hw[1]
    for name, idx in (("missing_xor", m.missing_xor), ("untracked", m.untracked)):
        if len(idx) and (idx.min() < 0 or idx.max() >= size):
            _fail(f"{name} hors de la carte")
    if (np.diff(f.timestamp.to_numpy().astype(np.int64)) <= 0).any():
        _fail("cartes non strictement croissantes")


def _check_cells(m: TargetMonth, nodes: pd.DataFrame, frame_hw: tuple[int, int]) -> None:
    c = m.cells
    if len(c) != len(nodes):
        _fail(f"{len(c)} cellules dans le magasin pour {len(nodes)} nœuds")
    for col in KEY_COLUMNS:
        if not np.array_equal(c[col].to_numpy(), nodes[col].to_numpy().astype(c[col].dtype)):
            _fail(f"colonne {col} différente de celle du jeu de nœuds")
    y0, x0, h, w = (c[k].to_numpy().astype(np.int64) for k in ("y0", "x0", "h", "w"))
    if ((y0 < 0) | (x0 < 0) | (y0 + h > frame_hw[0]) | (x0 + w > frame_hw[1])).any():
        _fail("fenêtre hors de la carte")
    if len(c):
        counts = np.add.reduceat(_POPCOUNT[m.bits], c.bit_offset.to_numpy(), dtype=np.int64)
        if not np.array_equal(counts, c.area_px.to_numpy()):
            _fail("aire du masque différente de area_px")
    if len(m.values) and int(m.values.min()) <= THRESHOLD_RAW:
        _fail("pixel de cellule sous le seuil de pluie")
    missing = np.setdiff1d(c.timestamp.to_numpy(), m.frames.timestamp.to_numpy())
    if len(missing):
        _fail(f"{len(missing)} instant(s) de nœuds sans carte (premier : {pd.Timestamp(missing[0])})")


def validate_month(m: TargetMonth, nodes: pd.DataFrame, frame_hw: tuple[int, int]) -> None:
    """Une cellule par nœud (mêmes clés et fenêtres, même ordre), masques d'aire area_px, valeurs au-dessus du seuil,
    tableaux et offsets cohérents, cartes croissantes couvrant tous les instants des nœuds."""
    _check_layout(m, frame_hw)
    _check_cells(m, nodes, frame_hw)


def write_month(month_dir: Path, m: TargetMonth, summary: dict) -> None:
    """Écrit le mois de façon atomique ; DONE est retiré d'abord (fsync du dossier) et écrit en dernier."""
    month_dir = Path(month_dir)
    month_dir.mkdir(parents=True, exist_ok=True)
    (month_dir / DONE).unlink(missing_ok=True)
    fsync_dir(month_dir)
    atomic_parquet(m.cells, month_dir / CELLS)
    atomic_parquet(m.frames, month_dir / FRAMES)
    for name, arr in ((BITS, m.bits), (VALUES, m.values), (MISS_REF, m.missing_ref), (MISS_XOR, m.missing_xor),
                      (UNTRACKED, m.untracked)):
        atomic_npy(month_dir / name, np.ascontiguousarray(arr))
    payload = {**summary, "target_format": TARGET_FORMAT, "n_cells": len(m.cells), "n_frames": len(m.frames),
               "frame_hw": list(m.frame_hw)}
    atomic_write_bytes(month_dir / SUMMARY, json.dumps(payload, indent=2).encode())
    atomic_write_bytes(month_dir / DONE, b"")


def open_month(month_dir: Path, mmap: bool = True) -> TargetMonth:
    """Lit un mois terminé (tableaux en mémoire projetée par défaut) et vérifie sa cohérence interne."""
    month_dir = Path(month_dir)
    if not (month_dir / DONE).exists():
        raise FileNotFoundError(f"{month_dir} : mois du magasin de cibles inachevé (pas de {DONE})")
    summary = json.loads((month_dir / SUMMARY).read_text())
    if summary.get("target_format") != TARGET_FORMAT:
        _fail(f"{month_dir} : format {summary.get('target_format')} (attendu {TARGET_FORMAT})")
    mode = "r" if mmap else None

    def arr(name: str) -> np.ndarray:
        return np.load(month_dir / name, mmap_mode=mode, allow_pickle=False)

    m = TargetMonth(cells=pd.read_parquet(month_dir / CELLS).astype(CELL_DTYPES), bits=arr(BITS),
                    values=arr(VALUES), frames=pd.read_parquet(month_dir / FRAMES).astype(FRAME_DTYPES),
                    missing_ref=arr(MISS_REF), missing_xor=arr(MISS_XOR), untracked=arr(UNTRACKED))
    try:
        if (summary.get("n_cells"), summary.get("n_frames")) != (len(m.cells), len(m.frames)):
            _fail(f"bilan ({summary.get('n_cells')}, {summary.get('n_frames')}) ≠ fichiers "
                  f"({len(m.cells)}, {len(m.frames)}) : écriture interrompue ?")
        _check_layout(m, tuple(summary["frame_hw"]))
    except (KeyError, TypeError) as exc:
        raise TargetValidationError(f"{month_dir} : bilan incomplet ({exc!r})") from exc
    except TargetValidationError as exc:
        raise TargetValidationError(f"{month_dir} : {exc}") from exc
    return m


def month_dirs(root: Path) -> list[Path]:
    """Mois terminés (DONE), triés."""
    return sorted(p for p in Path(root).iterdir() if p.is_dir() and (p / DONE).exists())
