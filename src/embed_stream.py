"""Plongements des cellules (E10, D41) : passe continue du prévisionniste entraîné sur tout l'enregistrement.

Chaque mois est parcouru carte par carte, entrées observées (pas de déroulé), sans gradient. La mémoire des pistes
suit la lignée d'une carte à la suivante (les numéros de piste du tracker continuent d'un mois à l'autre), repart de
zéro après un trou de plus de 15 min (D28) et oublie, toutes les PRUNE_EVERY cartes, les pistes absentes depuis plus
de PRUNE_AFTER. Chaque mois commence par un échauffement sur la fin du mois précédent (2 h par défaut, non écrit) :
un mois se calcule seul, à l'identique qu'il soit repris ou non.

<out>/<aaaa-mm>/ :
  z.npy               (N, d) float16 : entrée du décodeur (état après LSTM et GAT), ligne i = nœud i de nodes.parquet
  h.npy               (N, state_dim) float16 : état LSTM gardé par piste ([h₁ ‖ h₂] pour le sandwich)
  age.npy             (N,) int32 : pas de 5 min depuis la première détection de la piste par le tracker (mois
                      courant et précédent)
  inherit_weight.npy  (N,) float32 : part de l'état héritée de la lignée (0 : naissance)
  month_summary.json  n_nodes, n_frames, secondes
  DONE                écrit en dernier
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from atomic_io import atomic_npy, atomic_write_bytes, fsync_dir
from gat_batch import LatentStats, collate
from gat_eval import load_forecaster
from gat_model import Forecaster, StepOutput
from track_memory import TrackMemory
from track_run import DONE_FILE, check_run_config, git_sha, months_between, prepare_output
from tracker_state import TrackerConfig
from window_data import FrameNodes, NodeSource

logger = logging.getLogger(__name__)

STEP = pd.Timedelta(minutes=5)
GAP = pd.Timedelta(minutes=TrackerConfig().max_gap_min)  # D28 : au-delà, la mémoire repart de zéro
PRUNE_AFTER = max(GAP, (TrackerConfig().max_coast + 1) * STEP)  # une piste plus ancienne n'est plus un parent
PRUNE_EVERY = 12  # cartes entre deux élagages de la mémoire (sans effet sur les résultats)
DEFAULT_WARMUP_MIN = 120
OPEN_MONTHS = 2  # mois courant et mois d'échauffement
FLOAT16_MAX = float(np.finfo(np.float16).max)


@dataclass(frozen=True, eq=False)
class StreamStep:
    frame: FrameNodes
    out: StepOutput
    weight: torch.Tensor  # (1, N) part de l'état héritée de la lignée


@dataclass(frozen=True, eq=False)
class MonthTimes:
    warmup: pd.DatetimeIndex  # fin du mois précédent, non écrite
    month: pd.DatetimeIndex


def month_times(source: NodeSource, month: str, warmup: pd.Timedelta) -> MonthTimes:
    """Cartes du mois et cartes d'échauffement (fin du mois précédent, au plus warmup avant le début du mois)."""
    start = pd.Period(month, "M").start_time
    before = source.timestamps(f"{pd.Period(month, 'M') - 1}")
    if before.empty and warmup > pd.Timedelta(0):
        logger.warning("%s : mois précédent absent, pas d'échauffement (début du mois à froid)", month)
    return MonthTimes(warmup=before[before >= start - warmup], month=source.timestamps(month))


def track_births(tracker_dir: Path, month: str) -> pd.Series:
    """Première détection de chaque piste (track_id -> instant) sur le mois et le mois précédent."""
    months = [f"{pd.Period(month, 'M') - 1}", month]
    parts = [pd.read_parquet(tracker_dir / m / "detections.parquet", columns=["track_id", "timestamp"])
             for m in months if (tracker_dir / m / "detections.parquet").exists()]
    return pd.concat(parts).groupby("track_id").timestamp.min()


def _float16(values: torch.Tensor, what: str, month: str) -> np.ndarray:
    """Valeurs en float16, refusées si une n'est pas finie ou dépasse la plage du float16."""
    arr = values.cpu().numpy()
    if not np.isfinite(arr).all() or np.abs(arr).max(initial=0.0) > FLOAT16_MAX:
        raise ValueError(f"{month} : {what} non fini ou hors de la plage du float16 (max |x| "
                         f"{np.nanmax(np.abs(arr)):.3g})")
    return arr.astype(np.float16)


def stream_steps(model: Forecaster, source: NodeSource, times: Sequence[pd.Timestamp], stats: LatentStats,
                 device: torch.device) -> Iterator[StreamStep]:
    """Un pas du modèle par carte de times (triés), mémoire des pistes continue sauf après un trou > GAP. À appeler
    sous torch.no_grad, modèle en mode évaluation."""
    memory, last_seen, prev = TrackMemory.empty(1, model.state_dim, device), {}, None
    for i, t in enumerate(times):
        linked = prev is not None and t - prev <= GAP
        if not linked:
            memory, last_seen = TrackMemory.empty(1, model.state_dim, device), {}
        frame = source.frame(t, with_links=linked)
        batch = collate([frame], stats, device)
        h_in, c_in, weight = memory.inherit([(frame.link_child, frame.link_parent, frame.link_share)],
                                            batch.node_mask.shape[1])
        out = model.step(batch, h_in, c_in, weight)
        last_seen.update(dict.fromkeys(frame.track_id.tolist(), t))
        memory = memory.store([frame.track_id], out.h, out.c)
        if (i + 1) % PRUNE_EVERY == 0:
            last_seen = {tr: s for tr, s in last_seen.items() if t - s <= PRUNE_AFTER}
            memory = memory.only([last_seen.keys()])
        prev = t
        yield StreamStep(frame=frame, out=out, weight=weight)


@dataclass(frozen=True, eq=False)
class MonthEmbeddings:
    z: np.ndarray
    h: np.ndarray
    age: np.ndarray
    inherit_weight: np.ndarray
    n_frames: int


def embed_month(model: Forecaster, source: NodeSource, stats: LatentStats, month: str, births: pd.Series,
                warmup: pd.Timedelta, device: torch.device) -> MonthEmbeddings:
    """Plongements de tous les nœuds du mois ; ValueError si un nœud n'est pas écrit exactement une fois."""
    times, n_nodes = month_times(source, month, warmup), source.n_nodes(month)
    z = np.zeros((n_nodes, model.cfg.d_model), np.float16)
    h = np.zeros((n_nodes, model.state_dim), np.float16)
    age = np.zeros(n_nodes, np.int32)
    weight = np.zeros(n_nodes, np.float32)
    written = np.zeros(n_nodes, np.int32)
    in_month = set(times.month)
    with torch.no_grad():
        for step in stream_steps(model, source, list(times.warmup) + list(times.month), stats, device):
            f, n = step.frame, len(step.frame.rows)
            if f.t not in in_month:
                continue
            z[f.rows] = _float16(step.out.state[0, :n], "z", month)
            h[f.rows] = _float16(step.out.h[0, :n], "h", month)
            weight[f.rows] = step.weight[0, :n].cpu().numpy()
            age[f.rows] = ((f.t - pd.DatetimeIndex(births.reindex(f.track_id))) // STEP).to_numpy(np.int32)
            written[f.rows] += 1
    if (written != 1).any():
        raise ValueError(f"{month} : {int((written != 1).sum())} nœuds écrits 0 ou plusieurs fois")
    if (age < 0).any():
        raise ValueError(f"{month} : âge négatif (naissance des pistes incohérente avec les nœuds)")
    return MonthEmbeddings(z=z, h=h, age=age, inherit_weight=weight, n_frames=len(times.month))


def write_month(out: Path, emb: MonthEmbeddings, seconds: float) -> None:
    """Fichiers du mois, DONE en dernier."""
    out.mkdir(parents=True, exist_ok=True)
    for name, arr in (("z", emb.z), ("h", emb.h), ("age", emb.age), ("inherit_weight", emb.inherit_weight)):
        atomic_npy(out / f"{name}.npy", arr)
    summary = {"n_nodes": len(emb.z), "n_frames": emb.n_frames, "seconds": round(seconds, 1)}
    atomic_write_bytes(out / "month_summary.json", json.dumps(summary, indent=2).encode())
    atomic_write_bytes(out / DONE_FILE, b"")
    fsync_dir(out)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", type=Path, required=True, help="best.pt de gat_train")
    p.add_argument("--nodes", type=Path, required=True)
    p.add_argument("--tracker", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--start", required=True, help="premier mois AAAA-MM")
    p.add_argument("--end", required=True, help="dernier mois AAAA-MM")
    p.add_argument("--device", default="cpu")
    p.add_argument("--warmup-min", type=int, default=DEFAULT_WARMUP_MIN,
                   help="minutes de la fin du mois précédent passées avant le mois (non écrites)")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="saute les mois terminés (DONE)")
    mode.add_argument("--overwrite", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """Point d'entrée CLI ; retourne 0 en cas de succès."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    parser = build_parser()
    a = parser.parse_args(argv)
    try:
        months = [f"{y}-{m:02d}" for y, m in months_between(datetime.strptime(a.start, "%Y-%m"),
                                                             datetime.strptime(a.end, "%Y-%m"))]
    except ValueError as exc:
        parser.error(str(exc))
    if a.warmup_min < 0:
        parser.error("--warmup-min >= 0 requis")
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("--device cuda demandé mais CUDA est indisponible")
    device = torch.device(a.device)
    trained = load_forecaster(a.checkpoint, device)
    prepare_output(a.out, a.resume, a.overwrite)
    check_run_config(a.out, {"checkpoint_sha256": hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
                             "nodes": str(a.nodes.resolve()), "tracker": str(a.tracker.resolve()),
                             "warmup_min": a.warmup_min, "model_cfg": asdict(trained.model.cfg),
                             "provenance": {"git_sha": git_sha(), "checkpoint": str(a.checkpoint),
                                            "device": a.device}}, a.resume)
    source = NodeSource(a.nodes, a.tracker, trained.dims, max_months=OPEN_MONTHS)
    for month in months:
        if (a.out / month / DONE_FILE).exists():
            logger.info("%s déjà terminé", month)
            continue
        times = source.timestamps(month)
        if times.empty:
            logger.warning("%s : aucun nœud (mois absent ou non construit)", month)
            continue
        t0 = time.perf_counter()
        emb = embed_month(trained.model, source, trained.stats, month, track_births(a.tracker, month),
                          pd.Timedelta(minutes=a.warmup_min), device)
        seconds = time.perf_counter() - t0
        write_month(a.out / month, emb, seconds)
        logger.info("%s : %d nœuds, %d cartes en %.0f s", month, len(emb.z), emb.n_frames, seconds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
