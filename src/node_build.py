"""Constructeur du jeu de nœuds : chaque cellule suivie par le tracker v2 encodée par l'encodeur E7 figé, mois par mois.

Processus de lecture (DataLoader, sans CUDA) : cartes en flux, jointure tracker, recadrages, lots de même forme.
Processus principal : encodage (latent 120-d + sources en coordonnées carte), puis à la fin de chaque mois
assemblage, validation contre le tracker (un nœud par cellule suivie) et écriture atomique (DONE en dernier).
Reprise : les mois DONE lisibles sont sautés ; une configuration différente (encodeur, seuil, lots, tracker,
latent) est refusée, le nombre de processus et le dossier de données ne sont pas comparés.

  PYTHONPATH=src python src/node_build.py --start 2016-01 --end 2018-12 --tracker-dir results/09_tracking_v2 \\
      --ckpt results/10_e7/train_v3/best.pt --out results/11_nodes --device cuda --workers 3 --resume
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import logging
import resource
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from atomic_io import atomic_write_bytes
from cell_delimitation import DATA_DIR
from cell_latent import EncodedBatch, LatentSpec, configure_determinism, encode_batch
from encoder_eval import load_encoder
from frame_stream import list_files
from node_crops import DONE as TRACKER_DONE
from node_crops import EncodeBatch, FileDone, FileUnit, NodeChunkDataset, identity_collate, load_tracked
from node_store import (NODE_FORMAT, NodeValidationError, assemble, open_month, validate_month,
                        write_month)
from source_encoder import EncoderConfig
from track_run import check_run_config, git_sha, month_window, months_between, prepare_output

logger = logging.getLogger("node_build")
FULL_RUN_FRAMES = 315_597  # cartes 2016-2018 (E6)
LOG_EVERY_BATCHES = 2000
WORKER_TIMEOUT_S = 600  # un processus de lecture bloqué arrête la construction au lieu de la figer
INPUTS = {"rate": "brut*12/100 (cell_shards.rate_mm_h)", "mask": "étiquette == local_id", "valid": "pixels != -1"}


@dataclass(frozen=True)
class BuildConfig:
    ckpt: Path
    tracker_dir: Path
    out: Path
    start: datetime
    end: datetime
    data_dir: Path = DATA_DIR
    device: str = "cuda"
    workers: int = 2
    chunk_frames: int = 32
    batch_px: int = 400_000
    threshold: float = 0.5
    start_time: datetime | None = None
    end_time: datetime | None = None

    def __post_init__(self) -> None:
        if self.workers < 0 or self.chunk_frames < 1 or self.batch_px < 1:
            raise ValueError("workers >= 0, chunk_frames >= 1 et batch_px >= 1 requis")
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError(f"seuil hors de [0, 1] : {self.threshold}")
        if self.start_time and self.end_time and self.start_time > self.end_time:
            raise ValueError(f"start_time {self.start_time} postérieur à end_time {self.end_time}")
        _check_disjoint(self.out, {"ckpt": self.ckpt, "tracker_dir": self.tracker_dir, "data_dir": self.data_dir})


def _check_disjoint(out: Path, inputs: dict[str, Path]) -> None:
    """--out ne doit ni contenir ni être contenu dans une entrée : --overwrite efface tout le dossier de sortie."""
    o = Path(out).resolve()
    for name, path in inputs.items():
        q = Path(path).resolve()
        if o == q or o in q.parents or q in o.parents:
            raise ValueError(f"--out {out} recouvre l'entrée {name} {path} : refusé (--overwrite l'effacerait)")


@dataclass
class _Memory:
    """Mémoire disponible minimale observée pendant la construction (Linux ; None ailleurs)."""
    min_available_mb: float | None = None

    def sample(self) -> None:
        now = _mem_available_mb()
        if now is not None:
            self.min_available_mb = now if self.min_available_mb is None else min(self.min_available_mb, now)


@dataclass
class _MonthState:
    """Accumulateur d'un mois en cours (local au processus principal)."""
    files_left: int
    parts: list[tuple[EncodeBatch, EncodedBatch]] = field(default_factory=list)
    stamps: list[np.ndarray] = field(default_factory=list)
    encode_s: float = 0.0
    frame_hw: tuple[int, int] = (0, 0)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _label(year: int, month: int) -> str:
    return f"{year}-{month:02d}"


def tracker_provenance(tracker_dir: Path) -> dict:
    """Configuration et SHA git du tracker (run_config.json de track_run) : comparés à la reprise."""
    config = json.loads((Path(tracker_dir) / "run_config.json").read_text())
    return {"tracker": config.get("tracker"), "git_sha": config.get("provenance", {}).get("git_sha")}


def run_config(cfg: BuildConfig, enc_cfg: EncoderConfig, spec: LatentSpec, ckpt_sha: str) -> dict:
    """Clés comparées à la reprise : tout ce qui change le contenu d'un mois. Les bornes de la plage, le nombre de
    processus et les chemins sont en provenance : une reprise peut étendre la plage (mois indépendants)."""
    device = torch.device(cfg.device)
    return {"encoder": {"config": dataclasses.asdict(enc_cfg), "ckpt_sha256": ckpt_sha, "threshold": cfg.threshold,
                        "device_type": device.type, "autocast": "bf16" if device.type == "cuda" else "fp32",
                        "batch_px": cfg.batch_px, "chunk_frames": cfg.chunk_frames, "inputs": INPUTS},
            "latent": spec.as_dict(), "tracker": tracker_provenance(cfg.tracker_dir), "node_format": NODE_FORMAT,
            "provenance": {"git_sha": git_sha(), "torch": torch.__version__, "data_dir": str(cfg.data_dir),
                           "ckpt": str(cfg.ckpt), "workers": cfg.workers, "start": f"{cfg.start:%Y-%m}",
                           "end": f"{cfg.end:%Y-%m}", "start_time": _iso(cfg.start_time),
                           "end_time": _iso(cfg.end_time)}}


def _iso(t: datetime | None) -> str | None:
    return t.isoformat() if t else None


def _check_tracker(cfg: BuildConfig, months: Sequence[tuple[int, int]]) -> None:
    unfinished = [_label(*m) for m in months if not (cfg.tracker_dir / _label(*m) / TRACKER_DONE).exists()]
    if unfinished:
        raise FileNotFoundError(f"mois du tracker absents ou inachevés dans {cfg.tracker_dir} : {unfinished}")


def pending_months(months: Sequence[tuple[int, int]], out: Path, latent_dim: int) -> list[tuple[int, int]]:
    """Mois à (re)faire : sans DONE, ou dont la sortie DONE est illisible (DONE retiré)."""
    pending = []
    for year, month in months:
        month_dir = out / _label(year, month)
        if (month_dir / "DONE").exists():
            try:
                open_month(month_dir, latent_dim=latent_dim)
                continue
            except (NodeValidationError, ValueError, FileNotFoundError) as exc:  # autre OSError : propagée
                logger.warning("%s : sortie illisible (%s), mois refait", month_dir.name, exc)
                (month_dir / "DONE").unlink(missing_ok=True)
        pending.append((year, month))
    return pending


def _in_window(cfg: BuildConfig, months: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Mois dont la fenêtre (start_time / end_time) n'est pas vide ; les autres sont écartés avec un message."""
    kept = [(y, m) for y, m in months if (lambda w: w[0] <= w[1])(month_window(y, m, cfg.start_time, cfg.end_time))]
    dropped = [_label(*m) for m in months if m not in kept]
    if dropped:
        logger.info("mois hors de la fenêtre --start-time / --end-time, écartés : %s", dropped)
    if not kept:
        raise ValueError("aucun mois dans la fenêtre demandée")
    return kept


def _units(cfg: BuildConfig, months: Sequence[tuple[int, int]]) -> list[FileUnit]:
    units = []
    for year, month in months:
        start, end = month_window(year, month, cfg.start_time, cfg.end_time)
        files = list_files(cfg.data_dir, start, end)
        if not files:
            raise FileNotFoundError(f"aucun fichier npz pour {_label(year, month)} dans {cfg.data_dir}")
        units += [FileUnit(path=p, month=_label(year, month), start=start, end=end) for p in files]
    return units


def finish_month(month: str, state: _MonthState, cfg: BuildConfig, enc_cfg: EncoderConfig, spec: LatentSpec,
                 wait_s: float) -> dict:
    """Assemble, valide contre le tracker et écrit un mois ; retourne son bilan."""
    year, mon = int(month[:4]), int(month[5:])
    start, end = month_window(year, mon, cfg.start_time, cfg.end_time)
    tracked = load_tracked(cfg.tracker_dir / month)
    tracked = tracked[(tracked.timestamp >= start) & (tracked.timestamp <= end)]
    stamps = np.concatenate(state.stamps) if state.stamps else np.zeros(0, dtype=np.int64)
    tracked_ns = pd.to_datetime(tracked.timestamp).to_numpy().astype("datetime64[ns]").astype(np.int64)
    unseen = set(tracked_ns.tolist()) - set(stamps.tolist())
    if unseen:
        raise NodeValidationError(f"{month} : {len(unseen)} carte(s) du tracker non lues dans les fichiers")
    m = assemble(state.parts, spec.dim)
    validate_month(m, tracked, state.frame_hw, enc_cfg, spec.dim)
    k = m.nodes.K.to_numpy()
    summary = {"month": month, "frames": int(len(stamps)), "nodes": int(len(m.nodes)), "sources": int(len(m.sources)),
               "k_zero": int((k == 0).sum()), "k_mean": float(k.mean()) if len(k) else 0.0,
               "encode_s": round(state.encode_s, 3), "wait_s": round(wait_s, 3)}
    write_month(cfg.out / month, m, summary)
    logger.info("%s : %d cartes, %d nœuds, %d sans source, K moyen %.1f", month, summary["frames"],
                summary["nodes"], summary["k_zero"], summary["k_mean"])
    return summary


def _loader(units: Sequence[FileUnit], cfg: BuildConfig, multiple: int) -> DataLoader:
    ds = NodeChunkDataset(files=units, tracker_dir=cfg.tracker_dir, chunk_frames=cfg.chunk_frames,
                          batch_px=cfg.batch_px, multiple=multiple)
    extra = ({"multiprocessing_context": "spawn", "prefetch_factor": 2, "timeout": WORKER_TIMEOUT_S}
             if cfg.workers else {})
    return DataLoader(ds, batch_size=None, num_workers=cfg.workers, collate_fn=identity_collate, **extra)


def _month_of(batch: EncodeBatch) -> str:
    return f"{pd.Timestamp(int(batch.t_ns[0])):%Y-%m}"


def _stream(units: Sequence[FileUnit], cfg: BuildConfig, model, enc_cfg: EncoderConfig, spec: LatentSpec,
            device: torch.device, memory: _Memory) -> tuple[list[dict], dict]:
    states = {u.month: _MonthState(files_left=sum(v.month == u.month for v in units)) for u in units}
    summaries, totals = [], {"wait_s": 0.0, "encode_s": 0.0, "batches": 0, "nodes": 0}
    month_wait = {m: 0.0 for m in states}
    iterator = iter(_loader(units, cfg, enc_cfg.pad_multiple))
    while True:
        t0 = time.perf_counter()
        item = next(iterator, None)
        waited = time.perf_counter() - t0
        totals["wait_s"] += waited
        if item is None:
            break
        if isinstance(item, FileDone):
            state = states[item.month]
            state.stamps.append(item.timestamps)
            state.files_left -= 1
            month_wait[item.month] += waited
            if state.files_left == 0:
                memory.sample()
                summaries.append(finish_month(item.month, states.pop(item.month), cfg, enc_cfg, spec,
                                              month_wait[item.month]))
            continue
        month = _month_of(item)
        if month not in states:
            raise NodeValidationError(f"lot du mois {month} hors des mois en cours {sorted(states)}")
        t1 = time.perf_counter()
        encoded = encode_batch(model, enc_cfg, spec, item, device, cfg.threshold)
        spent = time.perf_counter() - t1
        state = states[month]
        state.parts.append((dataclasses.replace(item, x=torch.empty(0)), encoded))  # tenseur d'entrée libéré
        state.encode_s += spent
        state.frame_hw = item.frame_hw
        month_wait[month] += waited
        totals["encode_s"] += spent
        totals["batches"] += 1
        totals["nodes"] += len(item.local_id)
        if totals["batches"] % LOG_EVERY_BATCHES == 0:
            memory.sample()
            logger.info("%d lots, %d nœuds encodés", totals["batches"], totals["nodes"])
    if states:
        raise NodeValidationError(f"mois incomplets en fin de flux : {sorted(states)}")
    return summaries, totals


def _mem_available_mb() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024
    except OSError:
        return None
    return None


def build(cfg: BuildConfig, resume: bool = False, overwrite: bool = False) -> tuple[list[dict], dict]:
    """Construit les mois demandés ; retourne (bilans des mois traités, mesures de débit)."""
    configure_determinism()
    months = _in_window(cfg, months_between(cfg.start, cfg.end))
    _check_tracker(cfg, months)
    device = torch.device(cfg.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda demandé mais CUDA est indisponible")
    ckpt_sha = sha256_file(cfg.ckpt)  # avant toute suppression de la sortie
    model, enc_cfg = load_encoder(cfg.ckpt, device)
    spec = LatentSpec.from_config(enc_cfg)
    prepare_output(cfg.out, resume, overwrite)
    check_run_config(cfg.out, run_config(cfg, enc_cfg, spec, ckpt_sha), resume)
    todo = pending_months(months, cfg.out, spec.dim)
    if len(todo) < len(months):
        logger.info("%d mois déjà terminés, sautés (reprise)", len(months) - len(todo))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    memory = _Memory()
    memory.sample()
    t0 = time.perf_counter()
    summaries, totals = _stream(_units(cfg, todo), cfg, model, enc_cfg, spec, device, memory) if todo else ([], {
        "wait_s": 0.0, "encode_s": 0.0, "batches": 0, "nodes": 0})
    totals["seconds"] = time.perf_counter() - t0
    totals["peak_cuda_mb"] = torch.cuda.max_memory_allocated(device) / 2 ** 20 if device.type == "cuda" else 0.0
    totals["min_mem_available_mb"] = memory.min_available_mb
    totals["peak_rss_mb"] = _peak_rss_mb()
    return summaries, totals


def _peak_rss_mb() -> dict[str, float]:
    """Pic de mémoire résidente du processus principal et des processus de lecture terminés (Mo)."""
    scale = 1 / 2 ** 20 if Path("/System").exists() else 1 / 1024  # macOS : octets ; Linux : Ko
    return {"main": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale, 1),
            "workers_max": round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * scale, 1)}


def smoke_report(summaries: Sequence[dict], totals: dict, workers: int) -> dict:
    """Débit mesuré et projection sur les 315 597 cartes de 2016-2018."""
    frames = sum(s["frames"] for s in summaries)
    seconds = max(totals["seconds"], 1e-9)
    fps = frames / seconds
    return {"workers": workers, "frames": frames, "nodes": totals["nodes"], "seconds": round(seconds, 2),
            "frames_per_s": round(fps, 3),
            "ms_per_cell_encode": round(1000 * totals["encode_s"] / max(totals["nodes"], 1), 3),
            "wait_fraction": round(totals["wait_s"] / seconds, 3),
            "projected_hours_full": round(FULL_RUN_FRAMES / fps / 3600, 2) if frames else None,
            "peak_cuda_mb": round(totals["peak_cuda_mb"], 1), "min_mem_available_mb": totals["min_mem_available_mb"],
            "peak_rss_mb": totals["peak_rss_mb"]}


def _parse_time(text: str | None) -> datetime | None:
    if not text:
        return None
    t = datetime.fromisoformat(text)
    if t.tzinfo is not None:
        raise ValueError(f"heure sans fuseau attendue (UTC implicite des données), reçu {text}")
    return t


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", required=True, help="premier mois YYYY-MM")
    p.add_argument("--end", required=True, help="dernier mois YYYY-MM")
    p.add_argument("--tracker-dir", type=Path, required=True)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--device", default="cuda")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--chunk-frames", type=int, default=32)
    p.add_argument("--batch-px", type=int, default=400_000)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--start-time", help="début ISO (restreint les mois)")
    p.add_argument("--end-time", help="fin ISO (restreint les mois)")
    p.add_argument("--smoke-report", type=Path, help="écrit le débit mesuré et la projection (JSON)")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--resume", action="store_true")
    group.add_argument("--overwrite", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """Point d'entrée CLI ; retourne 0 en cas de succès."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    parser = build_parser()
    a = parser.parse_args(argv)
    try:
        start, end = datetime.strptime(a.start, "%Y-%m"), datetime.strptime(a.end, "%Y-%m")
        start_time, end_time = _parse_time(a.start_time), _parse_time(a.end_time)
        cfg = BuildConfig(ckpt=a.ckpt, tracker_dir=a.tracker_dir, out=a.out, data_dir=a.data_dir, start=start,
                          end=end, device=a.device, workers=a.workers, chunk_frames=a.chunk_frames,
                          batch_px=a.batch_px, threshold=a.threshold, start_time=start_time, end_time=end_time)
    except ValueError as exc:
        parser.error(str(exc))
    summaries, totals = build(cfg, a.resume, a.overwrite)
    report = smoke_report(summaries, totals, cfg.workers)
    logger.info("bilan : %s", report)
    if a.smoke_report:
        a.smoke_report.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(a.smoke_report, json.dumps(report, indent=2).encode())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
