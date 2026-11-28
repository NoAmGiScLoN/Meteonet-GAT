"""Jointure des cellules suivies par le tracker v2 avec la segmentation de leur carte, et recadrages (sans torch).

Chaque cellule suivie (track_id > 0 dans detections.parquet, 35 px et plus par hystérésis) est retrouvée dans la
segmentation de sa carte par (instant, étiquette) — même cell_delimitation.segment, étiquettes déterministes — avec
contrôle d'égalité des aires et des centroïdes, puis recadrée (cell_shards.crop_label). Utilisé par le jeu de nœuds
(node_crops) et par le magasin de cibles (target_store), dans des processus de lecture CPU.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from cell_delimitation import segment
from cell_shards import crop_label

DETECTIONS = "detections.parquet"
DONE = "DONE"
TRACKED_COLUMNS = ["timestamp", "local_id", "track_id", "area_px", "cy", "cx"]
CENTROID_TOL_PX = 1e-3  # bincount (ici) et ndi.center_of_mass (tracker) : écarts d'arrondi seulement

Tracked = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]  # étiquettes, pistes, aires, cy, cx
TrackedIndex = Mapping[int, Tracked]  # instant (ns) -> cellules suivies de la carte


class NodeJoinError(ValueError):
    """Cellule du tracker introuvable dans la segmentation de sa carte, ou d'aire différente."""


@dataclass(frozen=True, eq=False)
class NodeCrop:
    t: datetime
    local_id: int
    track_id: int
    area: int
    y0: int
    x0: int
    raw: np.ndarray  # int16, nul hors cellule
    cell_mask: np.ndarray  # bool
    invalid: np.ndarray  # bool, pixels manquants (-1) du recadrage


@dataclass(frozen=True)
class FileUnit:
    """Un fichier npz à traiter ; start / end restreignent la fenêtre (bornes incluses)."""
    path: Path
    month: str  # aaaa-mm : dossier du tracker
    start: datetime | None = None
    end: datetime | None = None


def load_tracked(month_dir: Path) -> pd.DataFrame:
    """Cellules suivies d'un mois du tracker, triées par (instant, étiquette) ; le mois doit être terminé (DONE)."""
    month_dir = Path(month_dir)
    if not (month_dir / DONE).exists():
        raise FileNotFoundError(f"{month_dir} : mois du tracker inachevé (pas de {DONE})")
    det = pd.read_parquet(month_dir / DETECTIONS, columns=TRACKED_COLUMNS)
    tracked = det[det.track_id > 0].sort_values(["timestamp", "local_id"]).reset_index(drop=True)
    if tracked.duplicated(["timestamp", "local_id"]).any():
        raise ValueError(f"{month_dir} : clés (timestamp, local_id) en double dans {DETECTIONS}")
    return tracked


def tracked_index(tracked: pd.DataFrame) -> TrackedIndex:
    """{instant en ns : (étiquettes, pistes, aires, cy, cx)} ; tracked doit être trié par instant (load_tracked)."""
    stamps = pd.to_datetime(tracked.timestamp).to_numpy().astype("datetime64[ns]").astype(np.int64)
    if (np.diff(stamps) < 0).any():
        raise ValueError("cellules suivies non triées par instant")
    keys, starts = np.unique(stamps, return_index=True)
    columns = [tracked[c].to_numpy() for c in ("local_id", "track_id", "area_px", "cy", "cx")]
    parts = [np.split(col, starts[1:]) for col in columns]
    return {int(k): tuple(part[i] for part in parts) for i, k in enumerate(keys)}


def crop_tracked(R: np.ndarray, t: datetime, ids: np.ndarray, tracks: np.ndarray, areas: np.ndarray,
                 cy: np.ndarray, cx: np.ndarray, seg: tuple[np.ndarray, int] | None = None) -> list[NodeCrop]:
    """Recadrages des cellules suivies d'une carte ; NodeJoinError si une étiquette manque, ou si son aire ou son
    centroïde diffère de celui du tracker (deux cellules de même aire ne peuvent pas être permutées).
    seg = (étiquettes, n) de segment(R) déjà calculé, pour ne pas segmenter deux fois la même carte."""
    labels, n = seg if seg is not None else segment(R)[:2]
    flat = labels.ravel()
    observed = np.bincount(flat, minlength=n + 1)
    yy, xx = np.indices(labels.shape)
    safe = np.maximum(observed, 1)
    oy = np.bincount(flat, weights=yy.ravel(), minlength=n + 1) / safe
    ox = np.bincount(flat, weights=xx.ravel(), minlength=n + 1) / safe
    objects = ndi.find_objects(labels)
    crops = []
    for lid, track, area, y, x in zip(ids.tolist(), tracks.tolist(), areas.tolist(), cy.tolist(), cx.tolist()):
        known = 1 <= lid <= n
        if not known or observed[lid] != area or max(abs(oy[lid] - y), abs(ox[lid] - x)) > CENTROID_TOL_PX:
            got = f"aire {observed[lid]}, centroïde ({oy[lid]:.3f}, {ox[lid]:.3f})" if known else "absente"
            raise NodeJoinError(f"{t} : étiquette {lid} (piste {track}) d'aire {area}, centroïde ({y:.3f}, {x:.3f}) "
                                f"au tracker ; {got} à la segmentation ({n} cellules)")
        y0, x0, raw, mask, invalid = crop_label(R, labels, lid, objects[lid - 1])
        crops.append(NodeCrop(t=t, local_id=lid, track_id=track, area=area, y0=y0, x0=x0, raw=raw,
                              cell_mask=mask, invalid=invalid))
    return crops
