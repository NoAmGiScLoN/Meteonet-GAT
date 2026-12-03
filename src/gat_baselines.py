"""Références du prévisionniste (E9), en sources diff7 à rendre sur la carte cible t+k :

- persistance : les sources de la carte d'origine j, inchangées ;
- advection : chaque cellule déplacée de k pas à sa vitesse du tracker (v_y, v_x en pixels par pas, estimée à j
  à partir du passé seulement), forme et intensité inchangées ;
- plancher de l'encodeur (« encoder ») : les sources E7 des cellules observées à t+k qui descendent de j ; c'est
  l'erreur de la représentation elle-même sur la même cible, pas une prévision.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from window_data import GLOBAL_COLUMNS, FrameNodes

METHODS = ("persistence", "advection", "encoder")
_VY, _VX = GLOBAL_COLUMNS.index("v_y"), GLOBAL_COLUMNS.index("v_x")


def _flat(frame: FrameNodes, keep: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(sources concaténées (ΣK, 8), indice du nœud de chaque source) des nœuds gardés."""
    idx = np.arange(len(frame.track_id)) if keep is None else np.flatnonzero(keep)
    parts = [frame.sources[i, :frame.n_src[i]] for i in idx]
    owner = np.repeat(idx, frame.n_src[idx])
    return (np.concatenate(parts) if parts else np.zeros((0, 8), np.float32)), owner


def predictions(frames: Sequence[FrameNodes], j: int, k: int, keep: np.ndarray) -> dict[str, np.ndarray]:
    """Sources (S, 8) en pixels de la carte prédites à j + k par chaque référence ; keep : cellules gardées à j + k."""
    origin, owner = _flat(frames[j])
    shifted = origin.copy()
    shifted[:, 0] += k * frames[j].globals[owner, _VX]
    shifted[:, 1] += k * frames[j].globals[owner, _VY]
    encoder, _ = _flat(frames[j + k], np.asarray(keep, dtype=bool))
    return {"persistence": origin, "advection": shifted, "encoder": encoder}
