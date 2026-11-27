"""Jeu de nœuds, encodage (processus principal) : sources diff7 en coordonnées carte et latent par cellule.

Le latent concatène deux moyennes pondérées par la fraction de pixels de la cellule dans chaque case de la grille :
la dernière carte du décodeur (stride 2, base_ch canaux) et le goulot après le contexte global (stride 32,
relu(context), 4·base_ch canaux au plus). Les cartes sont capturées par des crochets avant / pendant forward : le
code de l'encodeur E7 n'est pas modifié. Sources : select_sources (seuil, NMS, limite de compression, cap), puis
positions décalées de l'origine du recadrage (X = x + x0, Y = y + y0) ; les autres colonnes restent brutes.
"""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F

from encoder_step import encode
from node_crops import EncodeBatch
from source_encoder import EncoderConfig, SourceEncoder, select_sources

LATENT_DTYPE = np.float16
DECODER_STRIDE = 2


class NonFiniteOutput(ValueError):
    """Sortie de l'encodeur non finie (latent ou sources), ou hors de la plage float16 du latent."""


@dataclass(frozen=True)
class LatentSpec:
    decoder_dim: int
    bottleneck_dim: int
    bottleneck_stride: int
    pool: str = "moyenne pondérée par la fraction de pixels de la cellule"
    dtype: str = "float16"

    @classmethod
    def from_config(cls, cfg: EncoderConfig) -> LatentSpec:
        return cls(decoder_dim=cfg.base_ch, bottleneck_dim=min(cfg.base_ch * 2 ** cfg.depth, 4 * cfg.base_ch),
                   bottleneck_stride=cfg.pad_multiple)

    @property
    def dim(self) -> int:
        return self.decoder_dim + self.bottleneck_dim

    def as_dict(self) -> dict:
        return {**asdict(self), "dim": self.dim}


@dataclass(frozen=True, eq=False)
class EncodedBatch:
    latent: np.ndarray  # (B, dim) float16
    K: np.ndarray  # (B,) int32
    sources: np.ndarray  # (ΣK, 8) float32, [X, Y, A, a, b, θ, 0, w] bruts, X / Y en pixels carte


@contextmanager
def capture_features(model: SourceEncoder) -> Iterator[dict[str, torch.Tensor]]:
    """{'decoder': sortie de up[-1], 'bottleneck': relu(context)} du dernier forward ; crochets toujours retirés."""
    feats: dict[str, torch.Tensor] = {}
    hooks = [model.up[-1].register_forward_hook(lambda _m, _i, out: feats.__setitem__("decoder", out)),
             model.context.register_forward_hook(lambda _m, _i, out: feats.__setitem__("bottleneck", F.relu(out)))]
    try:
        yield feats
    finally:
        for hook in hooks:
            hook.remove()


def masked_pool(feat: torch.Tensor, mask: torch.Tensor, stride: int) -> torch.Tensor:
    """Moyenne (B, C) de feat (B, C, H/stride, W/stride) pondérée par la fraction du masque (B, H, W) par case."""
    weights = F.avg_pool2d(mask[:, None].float(), stride)
    total = weights.sum((2, 3))
    if (total <= 0).any():
        raise ValueError("masque de cellule vide : moyenne impossible")
    return (feat.float() * weights).sum((2, 3)) / total


def to_frame(params: np.ndarray, y0: int, x0: int) -> np.ndarray:
    """Copie des sources (K, 8) dont x (colonne 0) est décalé de x0 et y (colonne 1) de y0 : pixels de la carte."""
    out = np.array(params, dtype=np.float32, copy=True)
    out[:, 0] += x0
    out[:, 1] += y0
    return out


def configure_determinism() -> None:
    """Noyaux cuDNN déterministes : mêmes sorties d'une exécution à l'autre."""
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _cells(batch: EncodeBatch, rows: np.ndarray) -> str:
    return ", ".join(f"(t={int(batch.t_ns[i])} ns, étiquette {int(batch.local_id[i])})" for i in rows[:5])


def _latent(feats: dict[str, torch.Tensor], mask: torch.Tensor, spec: LatentSpec, batch: EncodeBatch) -> np.ndarray:
    dims = (feats["decoder"].shape[1], feats["bottleneck"].shape[1])
    if dims != (spec.decoder_dim, spec.bottleneck_dim):
        raise ValueError(f"cartes capturées de {dims} canaux, spécification {spec.decoder_dim, spec.bottleneck_dim}")
    pooled = torch.cat([masked_pool(feats["decoder"], mask, DECODER_STRIDE),
                        masked_pool(feats["bottleneck"], mask, spec.bottleneck_stride)], 1).cpu().numpy()
    bad = ~np.isfinite(pooled).all(1) | (np.abs(np.nan_to_num(pooled)) > np.finfo(LATENT_DTYPE).max).any(1)
    if bad.any():
        raise NonFiniteOutput(f"latent non fini ou hors de la plage float16 : {_cells(batch, np.flatnonzero(bad))}")
    return pooled.astype(LATENT_DTYPE)


@torch.no_grad()
def encode_batch(model: SourceEncoder, cfg: EncoderConfig, spec: LatentSpec, batch: EncodeBatch,
                 device: torch.device, threshold: float) -> EncodedBatch:
    """Encode un lot de même forme complétée : latent, nombre de sources et sources en coordonnées carte."""
    if model.training:
        raise ValueError("l'encodeur doit être en mode évaluation (model.eval())")
    x = batch.x.to(device)
    with capture_features(model) as feats:
        out = encode(model, x)
    latent = _latent(feats, x[:, 1], spec, batch)
    params, active = select_sources(out, batch.area.tolist(), list(zip(batch.h.tolist(), batch.w.tolist())), cfg,
                                    threshold)
    # les places gardées ne forment pas toujours un préfixe (une place sans position valide est sautée) : masque
    params, keep = params.cpu().numpy(), (active > 0).cpu().numpy()
    k = keep.sum(1).astype(np.int32)
    sources = [to_frame(params[i][keep[i]], int(batch.y0[i]), int(batch.x0[i])) for i in range(len(k))]
    bad = np.flatnonzero([not np.isfinite(src).all() for src in sources])
    if len(bad):
        raise NonFiniteOutput(f"sources non finies : {_cells(batch, bad)}")
    stacked = np.concatenate(sources) if sources else np.zeros((0, 8), dtype=np.float32)
    return EncodedBatch(latent=latent, K=k, sources=stacked)
