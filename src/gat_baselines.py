"""Références du prévisionniste (E9), en sources diff7 à rendre sur la carte cible t+k :

- persistance : les sources de la carte d'origine j, inchangées ;
- advection : chaque cellule déplacée de k pas à sa vitesse du tracker (v_y, v_x en pixels par pas, estimée à j
  à partir du passé seulement), forme et intensité inchangées ;
- advection idéale (« ideal_advection ») : chaque cellule déplacée en bloc de son vrai déplacement, suivi pas à pas
  le long de la lignée ; forme et intensité inchangées. Elle utilise le futur : ce n'est pas une prévision mais
  l'erreur qui reste avec un mouvement parfait. Sans descendant présent à j + k, la cellule garde l'advection ;
- plancher de l'encodeur (« encoder ») : les sources E7 des cellules observées à t+k qui descendent de j ; c'est
  l'erreur de la représentation elle-même sur la même cible, pas une prévision.

Vrai déplacement : à chaque pas, le mouvement d'une cellule enfant est son centre moins le centre de ses parents
pondéré par leur part (share_of_child) ; une scission donne le centre des enfants pondéré par l'aire, une fusion
déplace chaque parent du mouvement commun de la masse fusionnée (leur écart est gardé : se rapprocher est un
changement de forme, pas un mouvement). Une piste absente une carte garde son dernier centre connu.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from window_data import GLOBAL_COLUMNS, FrameNodes

METHODS = ("persistence", "advection", "ideal_advection", "encoder")
_VY, _VX = GLOBAL_COLUMNS.index("v_y"), GLOBAL_COLUMNS.index("v_x")
_CY, _CX = GLOBAL_COLUMNS.index("cy"), GLOBAL_COLUMNS.index("cx")
_LOG_AREA = GLOBAL_COLUMNS.index("log_area")

IdealShift = tuple[np.ndarray, np.ndarray]  # déplacement (N, 2) (dx, dy) des nœuds de j, masque (N,) des suivis


@dataclass(frozen=True)
class _Step:
    """Une carte après j : parents (piste, part) et mouvement de chaque nœud enfant, aire et piste des nœuds."""
    parents: dict[int, list[tuple[int, float]]]
    motion: dict[int, np.ndarray]
    area: np.ndarray
    track: np.ndarray


def _flat(frame: FrameNodes, keep: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(sources concaténées (ΣK, 8), indice du nœud de chaque source) des nœuds gardés."""
    idx = np.arange(len(frame.track_id)) if keep is None else np.flatnonzero(keep)
    parts = [frame.sources[i, :frame.n_src[i]] for i in idx]
    owner = np.repeat(idx, frame.n_src[idx])
    return (np.concatenate(parts) if parts else np.zeros((0, 8), np.float32)), owner


def _centers(frame: FrameNodes) -> np.ndarray:
    return frame.globals[:, [_CX, _CY]].astype(np.float64)


def _steps(frames: Sequence[FrameNodes], j: int, k_max: int) -> list[_Step]:
    """Mouvement de chaque nœud des cartes j + 1 … j + k_max, indépendant de la cellule suivie."""
    last: dict[int, np.ndarray] = {}
    for f in frames[:j + 1]:
        last.update(zip(f.track_id.tolist(), _centers(f)))
    steps = []
    for f in frames[j + 1:j + k_max + 1]:
        centers = _centers(f)
        parents: dict[int, list[tuple[int, float]]] = {}
        for c, p, s in zip(f.link_child.tolist(), f.link_parent.tolist(), f.link_share.tolist()):
            parents.setdefault(c, []).append((p, s))
        motion = {}
        for c, plist in parents.items():
            known = [(p, s) for p, s in plist if p in last and s > 0]
            total = sum(s for _, s in known)
            if total > 0:
                motion[c] = centers[c] - sum(s * last[p] for p, s in known) / total
        steps.append(_Step(parents, motion, np.exp(f.globals[:, _LOG_AREA].astype(np.float64)), f.track_id))
        last.update(zip(f.track_id.tolist(), centers))
    return steps


def _follow(seed: int, steps: Sequence[_Step]) -> list[np.ndarray | None]:
    """Déplacement cumulé de la cellule `seed` à chaque horizon (None sans descendant présent)."""
    state: dict[int, tuple[float, np.ndarray]] = {seed: (1.0, np.zeros(2))}  # piste -> (part issue de seed, dépl.)
    out = []
    for step in steps:
        present: dict[int, tuple[float, np.ndarray, float]] = {}
        for c, plist in step.parents.items():
            contrib = [(state[p][0] * s, state[p][1]) for p, s in plist if p in state and s > 0]
            if not contrib or c not in step.motion:
                continue
            frac = sum(w for w, _ in contrib)
            disp = sum(w * d for w, d in contrib) / frac + step.motion[c]
            present[int(step.track[c])] = (frac, disp, step.area[c] * frac)
        state = {**state, **{t: (frac, disp) for t, (frac, disp, _) in present.items()}}
        weight = sum(w for _, _, w in present.values())
        out.append(sum(w * d for _, d, w in present.values()) / weight if weight > 0 else None)
    return out


def ideal_shifts(frames: Sequence[FrameNodes], j: int, k_max: int) -> list[IdealShift]:
    """Advection idéale des nœuds de j pour chaque horizon 1 … k_max (indice k − 1) ; une seule traversée."""
    origin = frames[j]
    steps = _steps(frames, j, k_max)
    velocity = origin.globals[:, [_VX, _VY]].astype(np.float64)
    shifts = [k * velocity for k in range(1, k_max + 1)]
    matched = [np.zeros(len(origin.track_id), dtype=bool) for _ in range(k_max)]
    for n, track in enumerate(origin.track_id.tolist()):
        for k, disp in enumerate(_follow(track, steps)):
            if disp is not None:
                shifts[k][n], matched[k][n] = disp, True
    return [(s.astype(np.float32), m) for s, m in zip(shifts, matched)]


def predictions(frames: Sequence[FrameNodes], j: int, k: int, keep: np.ndarray,
                ideal: IdealShift | None = None) -> dict[str, np.ndarray]:
    """Sources (S, 8) en pixels de la carte prédites à j + k par chaque référence ; keep : cellules gardées à j + k ;
    ideal : advection idéale déjà calculée pour (j, k) (sinon calculée ici)."""
    origin, owner = _flat(frames[j])
    shifted = origin.copy()
    shifted[:, 0] += k * frames[j].globals[owner, _VX]
    shifted[:, 1] += k * frames[j].globals[owner, _VY]
    shift = (ideal if ideal is not None else ideal_shifts(frames, j, k)[k - 1])[0]
    moved = origin.copy()
    moved[:, :2] += shift[owner]
    encoder, _ = _flat(frames[j + k], np.asarray(keep, dtype=bool))
    return {"persistence": origin, "advection": shifted, "ideal_advection": moved, "encoder": encoder}
