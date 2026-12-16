"""États LSTM du prévisionniste (E9) tenus par piste, transmis par la lignée d'une carte à la suivante.

Un nœud reçoit Σ part × état du parent sur ses liens de lignée (continuation : part 1 ; fusion : parts dont la
somme vaut 1 ; scission : part 1 depuis le parent) et le poids Σ part des parents qui ont un état ; le modèle
complète avec son état initial appris (poids 1 − Σ). Une piste absente d'une carte (coast) garde son état.
Les mises à jour sont hors place, donc différentiables à travers le temps ; la mémoire n'est jamais modifiée.
"""
from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass

import numpy as np
import torch

Links = tuple[np.ndarray, np.ndarray, np.ndarray]  # (indice de l'enfant, piste parente, part)


def identity_links(tracks: np.ndarray) -> Links:
    """Chaque piste hérite d'elle-même (part 1) : pas prédit, sans naissance ni fusion."""
    tracks = np.asarray(tracks, dtype=np.int64)
    return np.arange(len(tracks), dtype=np.int64), tracks, np.ones(len(tracks), np.float32)


@dataclass(frozen=True, eq=False)
class TrackMemory:
    """États (h, c) de B fenêtres ; slots[b] : piste -> place dans h[b] et c[b]."""
    h: torch.Tensor  # (B, S, state_dim)
    c: torch.Tensor  # (B, S, state_dim)
    slots: tuple[dict[int, int], ...]

    @classmethod
    def empty(cls, batch: int, dim: int, device: torch.device) -> TrackMemory:
        return cls(h=torch.zeros(batch, 0, dim, device=device), c=torch.zeros(batch, 0, dim, device=device),
                   slots=tuple({} for _ in range(batch)))

    def detach(self) -> TrackMemory:
        """Mêmes états hors du graphe : à appeler aux coupures de la rétropropagation (nouvelle fenêtre, pas
        d'optimisation)."""
        return TrackMemory(h=self.h.detach(), c=self.c.detach(), slots=self.slots)

    def only(self, keep: Sequence[Collection[int]]) -> TrackMemory:
        """Nouvelle mémoire réduite aux pistes keep[b] (dans l'ordre de leurs places), états identiques ; les pistes
        absentes de la mémoire sont ignorées. Borne la mémoire d'une passe continue sur un mois."""
        if len(keep) != len(self.slots):
            raise ValueError(f"{len(self.slots)} ensembles de pistes attendus (reçu {len(keep)})")
        wanted = [set(k) for k in keep]
        kept = [sorted((s, t) for t, s in m.items() if t in w) for m, w in zip(self.slots, wanted)]
        b, d = len(kept), self.h.shape[2]
        s_new = max((len(k) for k in kept), default=0)
        index = torch.full((b, s_new), -1, dtype=torch.long)  # nouvelle place -> ancienne place (-1 : vide)
        for i, pairs in enumerate(kept):
            for j, (old_slot, _) in enumerate(pairs):
                index[i, j] = old_slot
        index = index.to(self.h.device)
        filled = (index >= 0)[..., None]
        gather = index.clamp(min=0)[..., None].expand(-1, -1, d)

        def pick(x: torch.Tensor) -> torch.Tensor:
            return torch.where(filled, torch.gather(x, 1, gather), x.new_zeros(()))

        slots = tuple({t: j for j, (_, t) in enumerate(pairs)} for pairs in kept)
        return TrackMemory(h=pick(self.h), c=pick(self.c), slots=slots)

    def inherit(self, links: Sequence[Links], n_nodes: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(h hérité (B, N, d), c hérité, poids (B, N) dans [0, 1]) pour les nœuds d'une carte."""
        b, s = len(self.slots), self.h.shape[1]
        share = np.zeros((b, n_nodes, max(s, 1)), np.float32)
        for i, (child, parent, part) in enumerate(links):
            child = np.asarray(child, dtype=np.int64)
            if len(child) and (child.min() < 0 or child.max() >= n_nodes):
                raise ValueError(f"indice d'enfant hors de la carte ({n_nodes} nœuds)")
            for ch, par, p in zip(child.tolist(), np.asarray(parent).tolist(), np.asarray(part).tolist()):
                slot = self.slots[i].get(int(par))
                if slot is not None:
                    share[i, ch, slot] += p
        weight = share.sum(-1)
        over = weight > 1
        share[over] /= weight[over][:, None]
        matrix = torch.from_numpy(share[..., :s]).to(self.h.device, self.h.dtype)
        weight = torch.from_numpy(np.minimum(weight, 1.0)).to(self.h.device, self.h.dtype)
        return matrix @ self.h, matrix @ self.c, weight

    def store(self, tracks: Sequence[np.ndarray], h: torch.Tensor, c: torch.Tensor) -> TrackMemory:
        """Nouvelle mémoire où les pistes tracks[b] (les len(tracks[b]) premiers nœuds de h[b]) prennent h, c ; les
        nœuds suivants (remplissage) sont ignorés."""
        b, s, d = self.h.shape
        if len(tracks) != b or h.shape[0] != b or h.shape != c.shape:
            raise ValueError(f"{b} éléments attendus, h et c de même forme (reçu {len(tracks)}, {tuple(h.shape)})")
        for tr in tracks:
            tr = np.asarray(tr, dtype=np.int64)
            if len(tr) > h.shape[1]:
                raise ValueError(f"{len(tr)} pistes pour {h.shape[1]} nœuds")
            if len(np.unique(tr)) != len(tr):
                raise ValueError("piste en double dans une carte")
        slots = [dict(m) for m in self.slots]
        for i, tr in enumerate(tracks):
            for t in np.asarray(tr, dtype=np.int64).tolist():
                slots[i].setdefault(int(t), len(slots[i]))
        s_new = max([len(m) for m in slots] + [s])
        index = torch.full((b, s_new), -1, dtype=torch.long)  # place -> nœud qui l'écrit (-1 : garder)
        for i, tr in enumerate(tracks):
            for node, t in enumerate(np.asarray(tr, dtype=np.int64).tolist()):
                index[i, slots[i][int(t)]] = node
        index = index.to(h.device)
        written = (index >= 0)[..., None]
        gather = index.clamp(min=0)[..., None].expand(-1, -1, d)

        def merge(old: torch.Tensor, new: torch.Tensor) -> torch.Tensor:
            grown = torch.cat([old, old.new_zeros(b, s_new - s, d)], 1)
            return torch.where(written, torch.gather(new, 1, gather), grown)

        return TrackMemory(h=merge(self.h, h), c=merge(self.c, c), slots=tuple(slots))
