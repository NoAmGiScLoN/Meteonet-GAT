"""Prévisionniste GAT-LSTM (E9) : un pas de 5 min pour toutes les cellules d'une carte (D36, D38).

- NodeEmbed : chaque source -> MLP sur ses variables relatives au centroïde, mise en commun par attention sur les
  sources du nœud, concaténée au latent E8 standardisé et aux variables globales -> d_model ;
- TrackLSTM : LSTMCell le long de la piste ; l'état d'entrée est l'état hérité par la lignée (track_memory),
  complété par l'état initial appris selon le poids 1 − Σ part (naissance : état initial seul) ;
- EdgeGAT : attention de type GATv2, dense et masquée, entre les nœuds d'une même carte à moins de radius_px,
  avec la géométrie de l'arête (dx, dy, distance, écart de vitesse) dans les scores ; ordre « after » (LSTM puis
  GAT, STGAT), « before » (GAT puis LSTM), « sandwich » (LSTM, GAT, puis un second LSTM des pistes sur la sortie
  du GAT ; l'état par piste est [h₁ ‖ h₂], de taille 2 d_model) ou « none » (ablation sans GAT) ;
- ResidualDecoder : par source, mise à jour résiduelle (position, pré-activations A, a, b, θ, w) appliquée après
  l'advection par la vitesse du tracker, plus un décalage par nœud et une porte de maintien
  keep = 1 − |1 − 2 σ(−z)| (1 en z = 0, vers 0 des deux côtés, sans zone plate). Les couches de sortie partent de
  zéro : le modèle non entraîné est exactement l'advection, et la porte a déjà un gradient (pente −1/2 en z = 0).
use_position=False (D40) : la position sur la carte (globales cy, cx) est masquée ; le modèle ne voit que la géométrie
relative (sources autour du centroïde, arêtes du GAT) et ne change pas quand toutes les cellules se translatent, sauf
pour les cellules tronquées : border_flag et missing_neighbor_flag (bord de carte, bord de couverture) restent visibles,
car ils expliquent une aire coupée ; ces cellules sont écartées de l'analyse des régimes.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from gat_batch import VELOCITY_SCALE, FrameBatch
from window_data import GLOBAL_COLUMNS

GAT_ORDERS = ("after", "before", "none", "sandwich")
N_SRC_FEATURES = 8  # (X − cx, Y − cy) / POS_SCALE, A, a, b, cos 2θ, sin 2θ, w
N_EDGE_FEATURES = 5  # dx, dy, distance (/ rayon), dv_x, dv_y (/ VELOCITY_SCALE)
N_DELTAS = 7  # Δx, Δy, ΔA, Δa, Δb, Δθ, Δw
POS_SCALE = 32.0  # px : ordre de grandeur de l'écart d'une source au centroïde
_PRE = [2, 3, 4, 5, 7]  # colonnes A, a, b, θ, w des sources brutes
POSITION_GLOBALS = [GLOBAL_COLUMNS.index(name) for name in ("cy", "cx")]


@dataclass(frozen=True)
class ModelConfig:
    latent_dim: int = 62
    n_globals: int = 10
    d_model: int = 128
    src_hidden: int = 64
    heads: int = 4
    gat_layers: int = 2
    radius_px: float = 150.0
    gat_order: str = "after"
    pos_step_px: float = 2.0  # px par unité de sortie de position
    checkpoint_gat: bool = True  # à l'entraînement, recalcule les tenseurs (B, N, N, d) du GAT au lieu de les garder
    use_position: bool = True  # False : position sur la carte masquée (représentation sans géographie, D40)

    def __post_init__(self) -> None:
        if self.gat_order not in GAT_ORDERS:
            raise ValueError(f"gat_order dans {GAT_ORDERS} requis (reçu {self.gat_order!r})")
        if self.d_model % self.heads:
            raise ValueError("d_model doit être un multiple de heads")


@dataclass(frozen=True, eq=False)
class StepOutput:
    sources: torch.Tensor  # (B, N, K, 8) prédites à t + 5 min
    keep: torch.Tensor  # (B, N, K) porte de maintien dans [0, 1], 0 sur le remplissage
    h: torch.Tensor  # (B, N, state_dim) état LSTM à garder par piste (non nul sur le remplissage : ne pas le stocker)
    c: torch.Tensor  # (B, N, state_dim)
    state: torch.Tensor  # (B, N, d) entrée du décodeur : état après LSTM et GAT (plongement de la cellule, D41) ;
    # même tenseur que h pour les ordres before et none


def advect(sources: torch.Tensor, velocity: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
    """Sources déplacées d'un pas à la vitesse (v_x, v_y) de leur nœud ; les autres colonnes et le remplissage
    inchangés."""
    shift = torch.zeros_like(sources)
    shift[..., :2] = velocity[:, :, None, :] * src_mask[..., None].to(sources.dtype)
    return sources + shift


def source_features(sources: torch.Tensor, center: torch.Tensor) -> torch.Tensor:
    """Variables par source (B, N, K, 8) : position relative au centroïde, pré-activations, angle doublé."""
    rel = (sources[..., :2] - center[:, :, None, :]) / POS_SCALE
    theta = sources[..., 5:6]
    return torch.cat([rel, sources[..., 2:5], torch.cos(2 * theta), torch.sin(2 * theta), sources[..., 7:8]], -1)


def masked_softmax(logits: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    """Softmax en float32 sur les places du masque, 0 ailleurs (ligne entièrement masquée : 0, sans NaN, y compris
    sous autocast fp16)."""
    filled = logits.float().masked_fill(~mask, torch.finfo(torch.float32).min)
    return (torch.softmax(filled, dim) * mask).to(logits.dtype)


def _mlp(n_in: int, hidden: int, n_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(n_in, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, n_out))


class NodeEmbed(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.src = _mlp(N_SRC_FEATURES, cfg.src_hidden, cfg.src_hidden)
        self.score = nn.Linear(cfg.src_hidden, 1)
        self.node = _mlp(cfg.src_hidden + cfg.latent_dim + cfg.n_globals, cfg.d_model, cfg.d_model)
        keep = torch.ones(cfg.n_globals)
        if not cfg.use_position:
            keep[POSITION_GLOBALS] = 0.0
        self.register_buffer("global_mask", keep, persistent=False)

    def forward(self, batch: FrameBatch, feats: torch.Tensor) -> torch.Tensor:
        h = self.src(feats)  # (B, N, K, s)
        w = masked_softmax(self.score(h).squeeze(-1), batch.src_mask, -1)
        pooled = (w[..., None] * h).sum(2) / w.sum(-1, keepdim=True).clamp(min=1e-9)
        return self.node(torch.cat([pooled, batch.latent, batch.globals * self.global_mask], -1))


class TrackLSTM(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cell = nn.LSTMCell(cfg.d_model, cfg.d_model)
        self.h0 = nn.Parameter(torch.zeros(cfg.d_model))
        self.c0 = nn.Parameter(torch.zeros(cfg.d_model))

    def forward(self, x: torch.Tensor, h_in: torch.Tensor, c_in: torch.Tensor,
                weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rest = (1 - weight)[..., None]
        h, c = h_in + rest * self.h0, c_in + rest * self.c0
        b, n, d = x.shape
        h, c = self.cell(x.reshape(b * n, d), (h.reshape(b * n, d), c.reshape(b * n, d)))
        return h.view(b, n, d), c.view(b, n, d)


class GATLayer(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.heads, self.dh = cfg.heads, cfg.d_model // cfg.heads
        self.left = nn.Linear(cfg.d_model, cfg.d_model)
        self.right = nn.Linear(cfg.d_model, cfg.d_model)
        self.edge = nn.Linear(N_EDGE_FEATURES, cfg.d_model, bias=False)
        self.att = nn.Parameter(torch.randn(cfg.heads, self.dh) / self.dh ** 0.5)
        self.out = nn.Linear(cfg.d_model, cfg.d_model)
        self.norm = nn.LayerNorm(cfg.d_model)

    def forward(self, x: torch.Tensor, edges: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        left = self.left(x).view(b, n, 1, self.heads, self.dh)
        right = self.right(x).view(b, 1, n, self.heads, self.dh)
        z = F.leaky_relu(left + right + self.edge(edges).view(b, n, n, self.heads, self.dh), 0.2)
        alpha = masked_softmax((z * self.att).sum(-1), adj[..., None], 2)  # (B, N, N, H)
        msg = torch.einsum("bijh,bjhd->bihd", alpha, right.squeeze(1)).reshape(b, n, -1)
        return self.norm(x + self.out(msg))


class EdgeGAT(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.radius = cfg.radius_px
        self.checkpoint = cfg.checkpoint_gat
        self.layers = nn.ModuleList(GATLayer(cfg) for _ in range(cfg.gat_layers))

    def forward(self, x: torch.Tensor, batch: FrameBatch) -> torch.Tensor:
        d = batch.center[:, None, :, :] - batch.center[:, :, None, :]  # (B, N, N, 2) : j − i
        dist = d.norm(dim=-1, keepdim=True)
        dv = (batch.velocity[:, None, :, :] - batch.velocity[:, :, None, :]) / VELOCITY_SCALE
        edges = torch.cat([d / self.radius, dist / self.radius, dv], -1)
        real = batch.node_mask[:, :, None] & batch.node_mask[:, None, :]
        adj = real & (dist.squeeze(-1) <= self.radius)
        for layer in self.layers:
            if self.checkpoint and self.training and torch.is_grad_enabled():
                x = checkpoint(layer, x, edges, adj, use_reentrant=False)
            else:
                x = layer(x, edges, adj)
        return x * batch.node_mask[..., None].to(x.dtype)


class ResidualDecoder(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.pos_step = cfg.pos_step_px
        self.body = nn.Sequential(nn.Linear(N_SRC_FEATURES + cfg.d_model, cfg.src_hidden), nn.GELU(),
                                  nn.Linear(cfg.src_hidden, cfg.src_hidden), nn.GELU())
        self.delta = nn.Linear(cfg.src_hidden, N_DELTAS)
        self.gate = nn.Linear(cfg.src_hidden, 1)
        self.shift = nn.Linear(cfg.d_model, 2)
        for layer in (self.delta, self.gate, self.shift):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, batch: FrameBatch, feats: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        k = feats.shape[2]
        body = self.body(torch.cat([feats, h[:, :, None, :].expand(-1, -1, k, -1)], -1))
        delta = self.delta(body)
        moved = advect(batch.sources, batch.velocity, batch.src_mask)
        pos = moved[..., :2] + self.pos_step * (delta[..., :2] + self.shift(h)[:, :, None, :])
        pre = moved[..., _PRE] + delta[..., 2:]
        out = torch.cat([pos, pre[..., :4], moved[..., 6:7], pre[..., 4:5]], -1)
        mask = batch.src_mask.to(out.dtype)
        raw = 2 * torch.sigmoid(-self.gate(body).squeeze(-1))
        keep = torch.where(raw <= 1, raw, 2 - raw) * mask  # 1 en z = 0, < 1 ailleurs, gradient partout
        return out * mask[..., None], keep


class Forecaster(nn.Module):
    """Un pas de prévision ; l'état hérité vient de TrackMemory.inherit et le nouvel état y retourne."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = NodeEmbed(cfg)
        self.lstm = TrackLSTM(cfg)
        self.gat = EdgeGAT(cfg) if cfg.gat_order != "none" else None
        self.lstm2 = TrackLSTM(cfg) if cfg.gat_order == "sandwich" else None
        self.decoder = ResidualDecoder(cfg)

    @property
    def state_dim(self) -> int:
        """Taille de l'état gardé par piste : un bloc d_model par LSTM."""
        return self.cfg.d_model * (2 if self.lstm2 is not None else 1)

    def step(self, batch: FrameBatch, h_in: torch.Tensor, c_in: torch.Tensor, weight: torch.Tensor) -> StepOutput:
        if h_in.shape[-1] != self.state_dim or c_in.shape != h_in.shape:
            raise ValueError(f"état hérité de taille {self.state_dim} attendu (reçu h {tuple(h_in.shape)}, "
                             f"c {tuple(c_in.shape)})")
        feats = source_features(batch.sources, batch.center)
        x = self.embed(batch, feats)
        if self.cfg.gat_order == "before":
            x = self.gat(x, batch)
        d = self.cfg.d_model
        h, c = self.lstm(x, h_in[..., :d], c_in[..., :d], weight)
        if self.lstm2 is not None:
            h2, c2 = self.lstm2(self.gat(h, batch), h_in[..., d:], c_in[..., d:], weight)
            state, h, c = h2, torch.cat([h, h2], -1), torch.cat([c, c2], -1)
        else:
            state = self.gat(h, batch) if self.cfg.gat_order == "after" else h
        sources, keep = self.decoder(batch, feats, state)
        return StepOutput(sources=sources, keep=keep, h=h, c=c, state=state)
