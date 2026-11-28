"""Stockage mensuel du jeu de nœuds (une ligne par cellule suivie) : assemblage, validation, écriture, lecture.

<racine>/<aaaa-mm>/ :
  nodes.parquet       timestamp, local_id, track_id, area_px, y0, x0, h, w, K, src_offset — trié (timestamp, local_id)
  latent.npy          (N, dim) float16, ligne i = nœud i
  sources.npy         (ΣK, 8) float32 [X, Y, A, a, b, θ, 0, w] bruts, X / Y en pixels carte ; nœud i :
                      sources[src_offset[i] : src_offset[i] + K[i]]
  month_summary.json  résumé du mois (node_format, n_nodes, n_sources inclus)
  DONE                écrit en dernier : présent = mois complet et validé
Les attributs du tracker (vitesse, drapeaux…) restent dans detections.parquet et se joignent par (timestamp, local_id).
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NoReturn

import numpy as np
import pandas as pd

from adaptive_fit import compression_k_limit
from atomic_io import atomic_npy, atomic_parquet, atomic_write_bytes, fsync_dir
from cell_latent import EncodedBatch
from node_crops import EncodeBatch
from source_encoder import EncoderConfig

NODE_FORMAT = 1
NODES, LATENT, SOURCES, SUMMARY, DONE = "nodes.parquet", "latent.npy", "sources.npy", "month_summary.json", "DONE"
KEY = ["timestamp", "local_id"]
NODE_DTYPES = {"timestamp": "datetime64[ns]", "local_id": "int64", "track_id": "int64", "area_px": "int64",
               "y0": "int32", "x0": "int32", "h": "int32", "w": "int32", "K": "int32", "src_offset": "int64"}
LATENT_DTYPE, SOURCE_DTYPE = np.float16, np.float32
N_COLS = 8
_BATCH_FIELDS = ("t_ns", "local_id", "track_id", "area", "y0", "x0", "h", "w")


class NodeValidationError(ValueError):
    """Mois du jeu de nœuds incohérent (avec le tracker, avec lui-même ou avec la configuration)."""


@dataclass(frozen=True, eq=False)
class NodeMonth:
    """Nœuds d'un mois : table triée par (timestamp, local_id), latents alignés, sources concaténées."""
    nodes: pd.DataFrame
    latent: np.ndarray
    sources: np.ndarray

    def sources_of(self, i: int) -> np.ndarray:
        start, k = int(self.nodes.src_offset.iat[i]), int(self.nodes.K.iat[i])
        return self.sources[start:start + k]


def _fail(message: str) -> NoReturn:
    raise NodeValidationError(message)


def _offsets(k: np.ndarray) -> np.ndarray:
    return np.cumsum(k, dtype=np.int64) - k


def _empty(latent_dim: int) -> NodeMonth:
    nodes = pd.DataFrame({c: pd.Series(dtype=d) for c, d in NODE_DTYPES.items()})
    return NodeMonth(nodes=nodes, latent=np.zeros((0, latent_dim), LATENT_DTYPE),
                     sources=np.zeros((0, N_COLS), SOURCE_DTYPE))


def _check_part(b: EncodeBatch, e: EncodedBatch, latent_dim: int) -> None:
    n = len(b.t_ns)
    if any(len(getattr(b, f)) != n for f in _BATCH_FIELDS) or len(e.K) != n or e.latent.shape != (n, latent_dim):
        _fail(f"lot incohérent : {n} clés, {len(e.K)} K, latent {e.latent.shape} (dimension {latent_dim})")
    if int(e.K.sum()) != len(e.sources) or e.sources.shape[1:] != (N_COLS,):
        _fail(f"lot incohérent : ΣK = {int(e.K.sum())} pour des sources {e.sources.shape}")


def assemble(parts: Sequence[tuple[EncodeBatch, EncodedBatch]], latent_dim: int) -> NodeMonth:
    """Concatène les lots encodés d'un mois puis trie nœuds, latents et sources par (timestamp, local_id)."""
    if not parts:
        return _empty(latent_dim)
    for b, e in parts:
        _check_part(b, e, latent_dim)
    cols = {f: np.concatenate([getattr(b, f) for b, _ in parts]) for f in _BATCH_FIELDS}
    k = np.concatenate([e.K for _, e in parts]).astype(np.int32)
    latent = np.concatenate([e.latent for _, e in parts]).astype(LATENT_DTYPE, copy=False)
    sources = np.concatenate([e.sources for _, e in parts]).astype(SOURCE_DTYPE, copy=False)
    order = np.lexsort((cols["local_id"], cols["t_ns"]))
    k_sorted = k[order]
    new_offsets = _offsets(k_sorted)
    gather = np.repeat(_offsets(k)[order] - new_offsets, k_sorted) + np.arange(int(k.sum()))
    nodes = pd.DataFrame({"timestamp": pd.to_datetime(cols["t_ns"][order]), "local_id": cols["local_id"][order],
                          "track_id": cols["track_id"][order], "area_px": cols["area"][order],
                          "y0": cols["y0"][order], "x0": cols["x0"][order], "h": cols["h"][order],
                          "w": cols["w"][order], "K": k_sorted, "src_offset": new_offsets})
    return NodeMonth(nodes=nodes.astype(NODE_DTYPES), latent=latent[order], sources=sources[gather])


def _check_layout(m: NodeMonth, latent_dim: int) -> None:
    n = len(m.nodes)
    if m.latent.shape != (n, latent_dim) or m.latent.dtype != LATENT_DTYPE:
        _fail(f"latent {m.latent.shape} {m.latent.dtype} pour {n} nœuds ({latent_dim}, float16 attendus)")
    k = m.nodes.K.to_numpy()
    if m.sources.ndim != 2 or m.sources.shape[1] != N_COLS or m.sources.dtype != SOURCE_DTYPE \
            or int(k.sum()) != len(m.sources):
        _fail(f"sources {m.sources.shape} {m.sources.dtype} pour ΣK = {int(k.sum())} (float32 attendu)")
    if (k < 0).any() or not np.array_equal(m.nodes.src_offset.to_numpy(), _offsets(k)):
        _fail("src_offset incohérent avec K")


def _check_keys(m: NodeMonth, tracked: pd.DataFrame) -> None:
    nd = m.nodes
    t, lid = nd.timestamp.to_numpy().astype(np.int64), nd.local_id.to_numpy()
    step = np.diff(t)
    if ((step < 0) | ((step == 0) & (np.diff(lid) <= 0))).any():
        _fail("nœuds non triés par (timestamp, local_id) ou en double")
    want = tracked.sort_values(KEY)
    if len(want) != len(nd):
        _fail(f"{len(nd)} nœuds pour {len(want)} cellules suivies")
    for col, theirs in (("timestamp", "timestamp"), ("local_id", "local_id"), ("track_id", "track_id"),
                        ("area_px", "area_px")):
        if not np.array_equal(nd[col].to_numpy(), want[theirs].to_numpy()):
            _fail(f"colonne {col} différente de celle du tracker")
    if (nd.track_id.to_numpy() <= 0).any():
        _fail("track_id <= 0")


def _k_limits(area: np.ndarray, cfg: EncoderConfig) -> np.ndarray:
    values, inverse = np.unique(area, return_inverse=True)
    limits = np.array([min(cfg.cap, compression_k_limit(int(a), cfg.n_par, cfg.compression_frac)) for a in values],
                      dtype=np.int64)
    return limits[inverse]


def _check_sources(m: NodeMonth, frame_hw: tuple[int, int], cfg: EncoderConfig) -> None:
    nd = m.nodes
    y0, x0, h, w = (nd[c].to_numpy().astype(np.int64) for c in ("y0", "x0", "h", "w"))
    if ((h < 1) | (w < 1) | (y0 < 0) | (x0 < 0) | (y0 + h > frame_hw[0]) | (x0 + w > frame_hw[1])).any():
        _fail("recadrage hors de la carte")
    if not (np.isfinite(m.sources).all() and np.isfinite(m.latent.astype(np.float32)).all()):
        _fail("sources ou latent non finis")
    k = nd.K.to_numpy()
    if (k > _k_limits(nd.area_px.to_numpy(), cfg)).any():
        _fail("K au-delà de min(cap, limite de compression)")
    rows = np.repeat(np.arange(len(nd)), k)
    x, y = m.sources[:, 0], m.sources[:, 1]
    if ((x < x0[rows]) | (x > x0[rows] + w[rows] - 1) | (y < y0[rows]) | (y > y0[rows] + h[rows] - 1)).any():
        _fail("source hors du recadrage de sa cellule")


def validate_month(m: NodeMonth, tracked: pd.DataFrame, frame_hw: tuple[int, int], cfg: EncoderConfig,
                   latent_dim: int) -> None:
    """Exactement un nœud par cellule suivie (clés, pistes et aires du tracker), table triée, tableaux alignés et
    typés, recadrages dans la carte, valeurs finies, sources dans leur recadrage, K <= min(cap, limite)."""
    _check_layout(m, latent_dim)
    _check_keys(m, tracked)
    _check_sources(m, frame_hw, cfg)


def write_month(month_dir: Path, m: NodeMonth, summary: dict) -> None:
    """Écrit le mois de façon atomique ; DONE est retiré d'abord (fsync du dossier) et écrit en dernier."""
    month_dir = Path(month_dir)
    month_dir.mkdir(parents=True, exist_ok=True)
    (month_dir / DONE).unlink(missing_ok=True)
    fsync_dir(month_dir)
    atomic_parquet(m.nodes, month_dir / NODES)
    atomic_npy(month_dir / LATENT, np.ascontiguousarray(m.latent))
    atomic_npy(month_dir / SOURCES, np.ascontiguousarray(m.sources))
    payload = {**summary, "node_format": NODE_FORMAT, "n_nodes": len(m.nodes), "n_sources": len(m.sources)}
    atomic_write_bytes(month_dir / SUMMARY, json.dumps(payload, indent=2).encode())
    atomic_write_bytes(month_dir / DONE, b"")


def open_month(month_dir: Path, latent_dim: int | None = None, mmap: bool = True) -> NodeMonth:
    """Lit un mois terminé (latent et sources en mémoire projetée par défaut) et vérifie sa cohérence interne."""
    month_dir = Path(month_dir)
    if not (month_dir / DONE).exists():
        raise FileNotFoundError(f"{month_dir} : mois du jeu de nœuds inachevé (pas de {DONE})")
    summary = json.loads((month_dir / SUMMARY).read_text())
    if summary.get("node_format") != NODE_FORMAT:
        _fail(f"{month_dir} : format {summary.get('node_format')} (attendu {NODE_FORMAT})")
    mode = "r" if mmap else None
    m = NodeMonth(nodes=pd.read_parquet(month_dir / NODES).astype(NODE_DTYPES),
                  latent=np.load(month_dir / LATENT, mmap_mode=mode, allow_pickle=False),
                  sources=np.load(month_dir / SOURCES, mmap_mode=mode, allow_pickle=False))
    try:
        if (summary.get("n_nodes"), summary.get("n_sources")) != (len(m.nodes), len(m.sources)):
            _fail(f"bilan ({summary.get('n_nodes')}, {summary.get('n_sources')}) ≠ fichiers "
                  f"({len(m.nodes)}, {len(m.sources)}) : écriture interrompue ?")
        _check_layout(m, m.latent.shape[1] if latent_dim is None else latent_dim)
    except NodeValidationError as exc:
        raise NodeValidationError(f"{month_dir} : {exc}") from exc
    return m


def month_dirs(root: Path) -> list[Path]:
    """Mois terminés (DONE), triés."""
    return sorted(p for p in Path(root).iterdir() if p.is_dir() and (p / DONE).exists())


def load_nodes(root: Path, months: Sequence[str] | None = None) -> pd.DataFrame:
    """Tables de nœuds des mois terminés, avec month et latent_row (ligne dans latent.npy du mois) ; un mois demandé
    absent ou inachevé lève FileNotFoundError."""
    done = {d.name: d for d in month_dirs(root)}
    wanted = sorted(done) if months is None else list(months)
    missing = [mo for mo in wanted if mo not in done]
    if missing:
        raise FileNotFoundError(f"mois absents ou inachevés dans {root} : {missing}")
    frames = [pd.read_parquet(done[mo] / NODES).assign(month=mo, latent_row=lambda d: np.arange(len(d)))
              for mo in wanted]
    if not frames:
        return _empty(0).nodes.assign(month=pd.Series(dtype=str), latent_row=pd.Series(dtype="int64"))
    return pd.concat(frames, ignore_index=True)
