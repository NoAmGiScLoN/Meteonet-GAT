"""Jeu de nœuds, côté processus de lecture : cartes en flux, jointure avec le tracker v2, recadrages, lots.

La jointure au tracker et les recadrages sont dans cell_join (sans torch, réexportés ici). Les recadrages sont groupés en lots de même
forme complétée : le contexte global de l'encodeur moyenne aussi les zéros de complétion, une cellule ne doit donc
jamais partager un lot avec une forme différente (sorties indépendantes de la composition des lots).
Entrées de l'encodeur : convention d'entraînement (masque = étiquette, validité = pixels non manquants).

Aucun calcul CUDA ici : ces fonctions tournent dans les processus DataLoader, l'encodage dans le principal.
"""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import IterableDataset, get_worker_info

from cell_join import (CENTROID_TOL_PX, DETECTIONS, DONE, TRACKED_COLUMNS, FileUnit, NodeCrop,  # noqa: F401
                       NodeJoinError, Tracked, TrackedIndex, crop_tracked, load_tracked, tracked_index)
from cell_shards import rate_mm_h
from npz_stream import iter_file_frames
from source_encoder import pad_batch


@dataclass(frozen=True, eq=False)
class EncodeBatch:
    """Lot de recadrages de même forme complétée (Hp, Wp) ; tableaux alignés sur la dimension du lot."""
    x: torch.Tensor  # (B, 3, Hp, Wp) float32 : racine du taux, masque, validité
    t_ns: np.ndarray  # int64
    local_id: np.ndarray
    track_id: np.ndarray
    area: np.ndarray
    y0: np.ndarray
    x0: np.ndarray
    h: np.ndarray
    w: np.ndarray
    frame_hw: tuple[int, int]


@dataclass(frozen=True, eq=False)
class FileDone:
    """Fin d'un fichier : instants (ns) de toutes les cartes lues dans la fenêtre."""
    path: Path
    month: str
    timestamps: np.ndarray  # int64


def _ceil_to(n: int, multiple: int) -> int:
    return -(-n // multiple) * multiple


def _inputs(c: NodeCrop) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return rate_mm_h(c), c.cell_mask, ~c.invalid  # même conversion qu'à l'entraînement (champs raw, cell_mask)


def _padded_shape(c: NodeCrop, multiple: int) -> tuple[int, int]:
    return _ceil_to(c.raw.shape[0], multiple), _ceil_to(c.raw.shape[1], multiple)


def _batch(crops: Sequence[NodeCrop], frame_hw: tuple[int, int], multiple: int) -> EncodeBatch:
    x, _ = pad_batch([_inputs(c) for c in crops], multiple)

    def col(values) -> np.ndarray:
        return np.array(list(values), dtype=np.int64)

    return EncodeBatch(x=x, t_ns=col(pd.Timestamp(c.t).value for c in crops),
                       local_id=col(c.local_id for c in crops), track_id=col(c.track_id for c in crops),
                       area=col(c.area for c in crops), y0=col(c.y0 for c in crops), x0=col(c.x0 for c in crops),
                       h=col(c.raw.shape[0] for c in crops), w=col(c.raw.shape[1] for c in crops),
                       frame_hw=(int(frame_hw[0]), int(frame_hw[1])))


def bucket_batches(crops: Sequence[NodeCrop], frame_hw: tuple[int, int], multiple: int, batch_px: int
                   ) -> list[EncodeBatch]:
    """Lots de même forme complétée, B·Hp·Wp <= batch_px (une cellule plus grande reste seule) ; ordre déterministe
    (Hp, Wp, instant, étiquette), indépendant de l'ordre d'entrée."""
    ordered = sorted(crops, key=lambda c: (*_padded_shape(c, multiple), pd.Timestamp(c.t).value, c.local_id))
    batches: list[EncodeBatch] = []
    i = 0
    while i < len(ordered):
        shape = _padded_shape(ordered[i], multiple)
        size = max(1, batch_px // (shape[0] * shape[1]))
        group = [c for c in ordered[i:i + size] if _padded_shape(c, multiple) == shape]
        batches.append(_batch(group, frame_hw, multiple))
        i += len(group)
    return batches


def identity_collate(item: object) -> object:
    """collate_fn du DataLoader (batch_size=None) : les éléments sont déjà des lots ; fonction de module (picklable)."""
    return item


class NodeChunkDataset(IterableDataset):
    """Flux de lots EncodeBatch un par un (groupés par paquet de chunk_frames cartes) puis FileDone, par fichier.

    Les fichiers sont répartis entre processus par pas (files[id::n]) ; le contenu des lots ne dépend que du fichier
    et de la position de la carte dans le fichier, jamais du nombre de processus. Un seul mois du tracker est gardé
    en mémoire par processus.
    """

    def __init__(self, files: Sequence[FileUnit], tracker_dir: Path, chunk_frames: int, batch_px: int,
                 multiple: int) -> None:
        super().__init__()
        if chunk_frames < 1 or batch_px < 1 or multiple < 1:
            raise ValueError("chunk_frames, batch_px et multiple doivent être >= 1")
        self.files = tuple(files)
        self.tracker_dir = Path(tracker_dir)
        self.chunk_frames = chunk_frames
        self.batch_px = batch_px
        self.multiple = multiple

    def _units(self) -> tuple[FileUnit, ...]:
        info = get_worker_info()
        return self.files if info is None else self.files[info.id::info.num_workers]

    def __iter__(self) -> Iterator[EncodeBatch | FileDone]:
        month, index = None, {}
        for unit in self._units():
            if unit.month != month:
                index = {}  # libère le mois précédent avant de charger le suivant
                month, index = unit.month, tracked_index(load_tracked(self.tracker_dir / unit.month))
            try:
                yield from self._file(unit, index)
            except NodeJoinError as exc:
                raise NodeJoinError(f"{unit.path.name} : {exc}") from exc

    def _file(self, unit: FileUnit, index: TrackedIndex) -> Iterator[EncodeBatch | FileDone]:
        stamps: list[int] = []
        chunk: list[NodeCrop] = []
        frame_hw = (0, 0)
        for t, R in iter_file_frames(unit.path, unit.start, unit.end):
            frame_hw = R.shape
            key = pd.Timestamp(t).value
            stamps.append(key)
            if key in index:
                chunk.extend(crop_tracked(R, t, *index[key]))
            if len(stamps) % self.chunk_frames == 0 and chunk:
                yield from bucket_batches(chunk, frame_hw, self.multiple, self.batch_px)
                chunk = []
        if chunk:
            yield from bucket_batches(chunk, frame_hw, self.multiple, self.batch_px)
        _check_no_missing_frames(unit, index, stamps)
        yield FileDone(path=unit.path, month=unit.month, timestamps=np.array(stamps, dtype=np.int64))


def _check_no_missing_frames(unit: FileUnit, index: TrackedIndex, stamps: Sequence[int]) -> None:
    """Toute carte du tracker comprise entre la première et la dernière carte lue doit avoir été lue."""
    if not stamps:
        return
    seen = set(stamps)
    missing = [k for k in index if stamps[0] <= k <= stamps[-1] and k not in seen]
    if missing:
        raise NodeJoinError(f"{unit.path.name} : {len(missing)} carte(s) du tracker absentes du fichier "
                            f"(première : {pd.Timestamp(min(missing))})")
