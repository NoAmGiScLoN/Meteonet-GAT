"""Données d'une fenêtre du prévisionniste (E9) : nœuds de chaque carte et passage de l'état LSTM par la lignée.

Pour chaque carte : les nœuds E8 de l'instant (ordre de nodes.parquet, ligne `rows` = ligne du magasin de cibles),
leurs dimensions de latent retenues, leurs sources diff7 complétées à K_max de la carte, et des variables du
tracker v2 jointes par (timestamp, local_id). Les liens de lignée (lineage.parquet : à l'instant t, piste parente
à la carte précédente -> piste enfant à t, part de l'enfant venue de ce parent) disent de quels états hérite chaque
nœud : continuation (part 1), fusion (somme des parts = 1), scission (part 1 depuis le parent), naissance (aucun).
La première carte d'une fenêtre ne reçoit aucun état. Une carte sans cellule suivie donne une carte vide.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from node_store import KEY, NodeMonth, open_month

STEP = pd.Timedelta(minutes=5)
GLOBAL_COLUMNS = ["cy", "cx", "v_y", "v_x", "log_area", "intensity_mean", "intensity_max", "border_flag",
                  "missing_neighbor_flag", "K"]
_DETECTION_COLUMNS = ["timestamp", "local_id", "cy", "cx", "v_y", "v_x", "intensity_mean", "intensity_max",
                      "border_flag", "missing_neighbor_flag"]
_LINEAGE_COLUMNS = ["t", "parent_track", "child_track", "share_of_child"]
_NO_LINKS = pd.DataFrame({c: pd.Series(dtype=d) for c, d in zip(_LINEAGE_COLUMNS,
                                                                 ("datetime64[ns]", "int64", "int64", "float64"))})
N_COLS = 8


@dataclass(frozen=True, eq=False)
class FrameNodes:
    """Nœuds d'une carte et liens de lignée reçus de la carte précédente."""
    t: pd.Timestamp
    month: str
    rows: np.ndarray  # int64 (N,) : lignes de nodes.parquet (et du magasin de cibles) du mois
    track_id: np.ndarray  # int64 (N,)
    latent: np.ndarray  # float32 (N, D)
    sources: np.ndarray  # float32 (N, K_max, 8), zéros au-delà de n_src
    n_src: np.ndarray  # int64 (N,)
    globals: np.ndarray  # float32 (N, len(GLOBAL_COLUMNS))
    link_child: np.ndarray  # int64 (M,) : indice du nœud enfant dans cette carte
    link_parent: np.ndarray  # int64 (M,) : piste parente (état tenu par piste)
    link_share: np.ndarray  # float32 (M,)


def handover(lineage: pd.DataFrame, tracks: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(indice de l'enfant dans tracks, piste parente, part) pour les liens de lignée dont l'enfant est présent."""
    position = {int(k): i for i, k in enumerate(np.asarray(tracks).tolist())}
    rows = lineage[lineage.child_track.isin(list(position))]
    child = np.array([position[int(c)] for c in rows.child_track], dtype=np.int64)
    return child, rows.parent_track.to_numpy(np.int64), rows.share_of_child.to_numpy(np.float32)


def descends_from(tracks: Sequence[np.ndarray], links: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
                  j: int, k: int) -> np.ndarray:
    """Masque des nœuds de la carte k (k > j) qui descendent, par la lignée, d'un nœud de la carte j."""
    if k <= j:
        raise ValueError(f"k > j requis (reçu j={j}, k={k})")
    alive = set(np.asarray(tracks[j]).tolist())
    mask = np.zeros(0, dtype=bool)
    for i in range(j + 1, k + 1):
        child, parent, _ = links[i]
        mask = np.zeros(len(tracks[i]), dtype=bool)
        mask[child[np.isin(parent, list(alive))]] = True
        alive |= set(np.asarray(tracks[i])[mask].tolist())  # pistes absentes une carte (coast) gardées
    return mask


@dataclass(frozen=True, eq=False)
class _Month:
    nodes: NodeMonth  # mémoire projetée
    globals: np.ndarray  # float32 (N, G), aligné sur nodes.parquet
    frame_rows: dict[int, tuple[int, int]]  # instant ns -> (début, fin) des lignes du mois
    lineage: dict[int, pd.DataFrame]  # instant ns -> liens de l'instant


def _load_month(nodes_dir: Path, tracker_dir: Path, month: str) -> _Month:
    m = open_month(nodes_dir / month)
    det = pd.read_parquet(tracker_dir / month / "detections.parquet", columns=_DETECTION_COLUMNS)
    joined = m.nodes[KEY + ["area_px", "K"]].merge(det, on=KEY, how="left", validate="one_to_one")
    if joined.cy.isna().any():
        raise ValueError(f"{month} : nœuds absents de detections.parquet du tracker")
    joined = joined.assign(log_area=np.log(joined.area_px.to_numpy(np.float64)))
    stamps = m.nodes.timestamp.to_numpy().astype("datetime64[ns]").astype(np.int64)
    keys, starts = np.unique(stamps, return_index=True)
    ends = np.append(starts[1:], len(stamps))
    lineage = pd.read_parquet(tracker_dir / month / "lineage.parquet", columns=_LINEAGE_COLUMNS)
    return _Month(nodes=m, globals=joined[GLOBAL_COLUMNS].to_numpy(np.float32),
                  frame_rows={int(k): (int(s), int(e)) for k, s, e in zip(keys, starts, ends)},
                  lineage={int(pd.Timestamp(t).value): g for t, g in lineage.groupby("t")})


class NodeSource:
    """Lecture des fenêtres depuis le jeu de nœuds E8 et le tracker v2 ; garde au plus max_months mois ouverts."""

    def __init__(self, nodes_dir: Path, tracker_dir: Path, latent_dims: np.ndarray, max_months: int = 8) -> None:
        if max_months < 1:
            raise ValueError("max_months >= 1 requis")
        self.nodes_dir, self.tracker_dir = Path(nodes_dir), Path(tracker_dir)
        self.latent_dims = np.asarray(latent_dims, dtype=np.int64)
        self.max_months = max_months
        self._months: OrderedDict[str, _Month] = OrderedDict()

    def _month(self, month: str) -> _Month:
        if month in self._months:
            self._months.move_to_end(month)
            return self._months[month]
        loaded = _load_month(self.nodes_dir, self.tracker_dir, month)
        self._months[month] = loaded
        if len(self._months) > self.max_months:
            self._months.popitem(last=False)
        return loaded

    def frame(self, t: pd.Timestamp, with_links: bool) -> FrameNodes:
        """Nœuds de la carte t ; with_links : liens de lignée depuis la carte précédente."""
        month = f"{t:%Y-%m}"
        mo = self._month(month)
        start, end = mo.frame_rows.get(int(t.value), (0, 0))
        nd = mo.nodes.nodes
        k = nd.K.to_numpy()[start:end].astype(np.int64)
        offsets = nd.src_offset.to_numpy()[start:end]
        sources = np.zeros((end - start, int(k.max()) if len(k) else 0, N_COLS), dtype=np.float32)
        for i, (o, n) in enumerate(zip(offsets.tolist(), k.tolist())):
            sources[i, :n] = mo.nodes.sources[o:o + n]
        tracks = nd.track_id.to_numpy()[start:end].astype(np.int64)
        links = mo.lineage.get(int(t.value), _NO_LINKS) if with_links else _NO_LINKS
        child, parent, share = handover(links, tracks)
        return FrameNodes(t=t, month=month, rows=np.arange(start, end, dtype=np.int64), track_id=tracks,
                          latent=np.asarray(mo.nodes.latent[start:end][:, self.latent_dims], dtype=np.float32),
                          sources=sources, n_src=k, globals=mo.globals[start:end], link_child=child,
                          link_parent=parent, link_share=share)

    def window(self, start: pd.Timestamp, n_frames: int) -> list[FrameNodes]:
        """Cartes start, start + 5 min, … ; la première ne reçoit aucun lien de lignée."""
        start = pd.Timestamp(start)
        return [self.frame(start + i * STEP, with_links=i > 0) for i in range(n_frames)]
