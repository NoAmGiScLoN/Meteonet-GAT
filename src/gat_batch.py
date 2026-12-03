"""Mise en lot des cartes de nœuds pour le prévisionniste (E9) : B cartes (une par fenêtre, au même pas) complétées à
N_max nœuds et K_max sources, avec leurs masques.

Les variables globales du tracker passent par des transformations fixes (positions rapportées à la carte, vitesses
en pas de VELOCITY_SCALE pixels, logarithmes pour les queues lourdes) ; le latent E8 est standardisé avec des
statistiques calculées sur le split d'entraînement (LatentStats). Les sources gardent leurs valeurs brutes
(pixels de la carte, pré-activations du rendu) : le modèle en tire ses propres variables relatives.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F

from window_data import GLOBAL_COLUMNS, N_COLS, FrameNodes

FRAME_HW = (565, 784)
WEIGHT_EPS = 1e-6  # poids total (amplitude × porte) sous lequel le déplacement d'un nœud n'est pas défini
VELOCITY_SCALE = 4.0  # px par pas : ordre de grandeur des vitesses (écart type ~3)
LOG_SCALE = 5.0
_COL = {name: i for i, name in enumerate(GLOBAL_COLUMNS)}


@dataclass(frozen=True)
class LatentStats:
    """Moyenne et écart type des dimensions de latent retenues (split d'entraînement)."""
    mean: np.ndarray  # float32 (D,)
    std: np.ndarray  # float32 (D,)

    def __post_init__(self) -> None:
        if self.mean.shape != self.std.shape or self.mean.ndim != 1:
            raise ValueError("mean et std doivent être des vecteurs de même taille")
        if not (np.isfinite(self.std).all() and (self.std > 0).all()):
            raise ValueError("écarts types finis et > 0 requis")

    @classmethod
    def identity(cls, dim: int) -> LatentStats:
        return cls(mean=np.zeros(dim, np.float32), std=np.ones(dim, np.float32))


@dataclass(frozen=True, eq=False)
class FrameBatch:
    """Lot de B cartes : N nœuds et K sources au plus par carte."""
    sources: torch.Tensor  # (B, N, K, 8) brutes, zéros sur le remplissage
    src_mask: torch.Tensor  # (B, N, K) bool
    node_mask: torch.Tensor  # (B, N) bool
    latent: torch.Tensor  # (B, N, D) standardisé
    globals: torch.Tensor  # (B, N, G) transformé (global_features)
    center: torch.Tensor  # (B, N, 2) centroïde (x, y) en pixels
    velocity: torch.Tensor  # (B, N, 2) vitesse (v_x, v_y) en pixels par pas


def global_features(raw: np.ndarray) -> np.ndarray:
    """Variables globales (N, G) dans l'ordre de GLOBAL_COLUMNS, ramenées à l'ordre de l'unité."""
    out = raw.astype(np.float32, copy=True)
    out[:, _COL["cy"]] = raw[:, _COL["cy"]] / FRAME_HW[0]
    out[:, _COL["cx"]] = raw[:, _COL["cx"]] / FRAME_HW[1]
    out[:, _COL["v_y"]] = raw[:, _COL["v_y"]] / VELOCITY_SCALE
    out[:, _COL["v_x"]] = raw[:, _COL["v_x"]] / VELOCITY_SCALE
    out[:, _COL["log_area"]] = raw[:, _COL["log_area"]] / LOG_SCALE
    for name in ("intensity_mean", "intensity_max", "K"):
        out[:, _COL[name]] = np.log1p(np.maximum(raw[:, _COL[name]], 0)) / LOG_SCALE
    return out


def collate(frames: Sequence[FrameNodes], stats: LatentStats, device: torch.device) -> FrameBatch:
    """Lot des cartes ; une carte vide donne une ligne de remplissage seulement (N et K valent au moins 1)."""
    n_max = max([len(f.track_id) for f in frames] + [1])
    k_max = max([int(f.n_src.max()) for f in frames if len(f.n_src)] + [1])
    b, dim, n_glob = len(frames), len(stats.mean), len(GLOBAL_COLUMNS)
    sources = np.zeros((b, n_max, k_max, N_COLS), np.float32)
    src_mask = np.zeros((b, n_max, k_max), bool)
    node_mask = np.zeros((b, n_max), bool)
    latent = np.zeros((b, n_max, dim), np.float32)
    glob = np.zeros((b, n_max, n_glob), np.float32)
    raw = np.zeros((b, n_max, n_glob), np.float32)
    for i, f in enumerate(frames):
        n, k = len(f.track_id), f.sources.shape[1]
        sources[i, :n, :k] = f.sources
        src_mask[i, :n] = np.arange(k_max)[None, :] < f.n_src[:, None]
        node_mask[i, :n] = True
        latent[i, :n] = (f.latent - stats.mean) / stats.std
        glob[i, :n] = global_features(f.globals)
        raw[i, :n] = f.globals
    center = raw[..., [_COL["cx"], _COL["cy"]]]
    velocity = raw[..., [_COL["v_x"], _COL["v_y"]]]

    def put(a: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(a)).to(device)

    return FrameBatch(sources=put(sources), src_mask=put(src_mask), node_mask=put(node_mask), latent=put(latent),
                      globals=put(glob), center=put(center), velocity=put(velocity))


def with_motion(batch: FrameBatch, sources: torch.Tensor, keep: torch.Tensor) -> FrameBatch:
    """Lot du pas suivant d'un déroulé : les sources prédites remplacent les sources, le centroïde avance du
    déplacement moyen des sources (pondéré par amplitude × porte), qui devient la vitesse ; le latent et les autres
    variables globales sont gardés. Un nœud sans poids garde sa vitesse."""
    weight = F.softplus(sources[..., 2]) * keep * batch.src_mask.to(sources.dtype)  # (B, N, K)
    total = weight.sum(-1, keepdim=True)
    shift = ((sources[..., :2] - batch.sources[..., :2]) * weight[..., None]).sum(2) / total.clamp(min=WEIGHT_EPS)
    velocity = torch.where(total > WEIGHT_EPS, shift, batch.velocity) * batch.node_mask[..., None].to(sources.dtype)
    center = batch.center + velocity
    scaled = torch.stack([center[..., 1] / FRAME_HW[0], center[..., 0] / FRAME_HW[1],
                          velocity[..., 1] / VELOCITY_SCALE, velocity[..., 0] / VELOCITY_SCALE], -1)
    cols = [_COL["cy"], _COL["cx"], _COL["v_y"], _COL["v_x"]]
    globals_ = batch.globals.clone()
    globals_[..., cols] = scaled * batch.node_mask[..., None].to(sources.dtype)
    return replace(batch, sources=sources, center=center, velocity=velocity, globals=globals_)
