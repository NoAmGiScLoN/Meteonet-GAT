"""Constructeur du magasin de cibles radar (E9) : pixels de chaque nœud, cellules non suivies, pixels manquants.

Processus de lecture (un fichier npz chacun, sans CUDA) : cartes en flux, une segmentation par carte, jointure
au tracker v2 (aire et centroïde), morceau de magasin par fichier. Processus principal : à la fin de chaque mois,
concaténation, validation contre le jeu de nœuds E8 (mêmes clés, mêmes fenêtres, même ordre) et écriture atomique
(DONE en dernier). Reprise : les mois DONE lisibles sont sautés ; un autre jeu de nœuds ou un autre tracker est
refusé, le nombre de processus et les chemins ne sont pas comparés.

  PYTHONPATH=src python src/target_build.py --start 2016-01 --end 2018-12 --tracker-dir results/09_tracking_v2 \\
      --nodes-dir results/11_nodes --out results/12_targets --workers 3 --resume
"""
from __future__ import annotations

import argparse
import json
import logging
import multiprocessing
from collections import deque
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from atomic_io import atomic_write_bytes
from cell_delimitation import DATA_DIR
from build_common import (FULL_RUN_FRAMES, check_disjoint, file_units, month_label, months_in_window, parse_time,
                          peak_rss_mb, tracker_provenance)
from cell_join import DONE as TRACKER_DONE
from cell_join import FileUnit, NodeJoinError, TrackedIndex, load_tracked, tracked_index
from npz_stream import iter_file_frames
from target_store import (TARGET_FORMAT, FramePart, TargetMonth, TargetValidationError, assemble, concat_months,
                          frame_part, open_month, validate_month, write_month)
from track_run import check_run_config, git_sha, month_window, months_between, prepare_output

logger = logging.getLogger("target_build")
NODES_DONE = "DONE"
NODES_TABLE = "nodes.parquet"  # lu directement : node_store importe torch (via adaptive_fit)
_NO_CELLS = (*(np.zeros(0, dtype=np.int64) for _ in range(3)), np.zeros(0), np.zeros(0))  # carte sans cellule suivie


@dataclass(frozen=True)
class BuildConfig:
    tracker_dir: Path
    nodes_dir: Path
    out: Path
    start: datetime
    end: datetime
    data_dir: Path = DATA_DIR
    workers: int = 2
    start_time: datetime | None = None
    end_time: datetime | None = None

    def __post_init__(self) -> None:
        if self.workers < 0:
            raise ValueError("workers >= 0 requis")
        if self.start_time and self.end_time and self.start_time > self.end_time:
            raise ValueError(f"start_time {self.start_time} postérieur à end_time {self.end_time}")
        check_disjoint(self.out, {"tracker_dir": self.tracker_dir, "nodes_dir": self.nodes_dir,
                                   "data_dir": self.data_dir})


@dataclass(frozen=True, eq=False)
class FileChunk:
    month: str
    chunk: TargetMonth
    seconds: float

    @property
    def frames(self) -> int:
        return len(self.chunk.frames)


def nodes_provenance(nodes_dir: Path) -> dict:
    """run_config.json du jeu de nœuds sans sa provenance : comparé à la reprise."""
    config = json.loads((Path(nodes_dir) / "run_config.json").read_text())
    return {k: v for k, v in config.items() if k != "provenance"}


def run_config(cfg: BuildConfig) -> dict:
    return {"nodes": nodes_provenance(cfg.nodes_dir), "tracker": tracker_provenance(cfg.tracker_dir),
            "target_format": TARGET_FORMAT,
            "provenance": {"git_sha": git_sha(), "data_dir": str(cfg.data_dir), "nodes_dir": str(cfg.nodes_dir),
                           "tracker_dir": str(cfg.tracker_dir), "workers": cfg.workers,
                           "start": f"{cfg.start:%Y-%m}", "end": f"{cfg.end:%Y-%m}",
                           "start_time": cfg.start_time.isoformat() if cfg.start_time else None,
                           "end_time": cfg.end_time.isoformat() if cfg.end_time else None}}


def _check_inputs(cfg: BuildConfig, months: Sequence[tuple[int, int]]) -> None:
    for root, done, kind in ((cfg.tracker_dir, TRACKER_DONE, "tracker"), (cfg.nodes_dir, NODES_DONE, "nœuds")):
        unfinished = [month_label(*m) for m in months if not (Path(root) / month_label(*m) / done).exists()]
        if unfinished:
            raise FileNotFoundError(f"mois du {kind} absents ou inachevés dans {root} : {unfinished}")


def _window(year: int, month: int, cfg: BuildConfig) -> list[str]:
    """Fenêtre effective du mois (bornes incluses, ISO) : enregistrée dans le bilan et comparée à la reprise."""
    return [t.isoformat() for t in month_window(year, month, cfg.start_time, cfg.end_time)]


def pending_months(months: Sequence[tuple[int, int]], cfg: BuildConfig) -> list[tuple[int, int]]:
    """Mois à (re)faire : sans DONE, dont la sortie DONE est illisible, ou construits sur une autre fenêtre
    (--start-time / --end-time) ; DONE est alors retiré."""
    pending = []
    for year, month in months:
        month_dir = cfg.out / month_label(year, month)
        if (month_dir / "DONE").exists():
            try:
                open_month(month_dir)
                built = json.loads((month_dir / "month_summary.json").read_text()).get("window")
                if built == _window(year, month, cfg):
                    continue
                logger.warning("%s : construit sur la fenêtre %s, mois refait", month_dir.name, built)
            except (TargetValidationError, ValueError, FileNotFoundError) as exc:
                logger.warning("%s : sortie illisible (%s), mois refait", month_dir.name, exc)
            (month_dir / "DONE").unlink(missing_ok=True)
        pending.append((year, month))
    return pending


@lru_cache(maxsize=1)
def _index(month_dir: Path) -> TrackedIndex:
    """Cellules suivies d'un mois, gardées pour les fichiers suivants du même mois (un seul mois par processus)."""
    return tracked_index(load_tracked(month_dir))


def _frame_parts(unit: FileUnit, index: TrackedIndex) -> Iterator[FramePart]:
    for t, R in iter_file_frames(unit.path, unit.start, unit.end):
        yield frame_part(R, t, *index.get(pd.Timestamp(t).value, _NO_CELLS))


def _chain(first: FramePart, rest: Iterator[FramePart]) -> Iterator[FramePart]:
    yield first
    yield from rest


def build_chunk(unit: FileUnit, tracker_dir: Path) -> FileChunk:
    """Morceau de magasin d'un fichier npz (fonction de module : exécutée dans un processus de lecture)."""
    t0 = time.perf_counter()
    parts = _frame_parts(unit, _index(Path(tracker_dir) / unit.month))
    try:
        first = next(parts, None)
        chunk = assemble([], (0, 0)) if first is None else assemble(_chain(first, parts), first.missing.shape)
    except NodeJoinError as exc:
        raise NodeJoinError(f"{unit.path.name} : {exc}") from exc
    return FileChunk(month=unit.month, chunk=chunk, seconds=time.perf_counter() - t0)


def finish_month(month: str, chunks: Sequence[FileChunk], cfg: BuildConfig) -> dict:
    """Concatène, valide contre le jeu de nœuds et écrit un mois ; retourne son bilan."""
    year, mon = int(month[:4]), int(month[5:])
    start, end = month_window(year, mon, cfg.start_time, cfg.end_time)
    kept = [c.chunk for c in chunks if c.frames]
    frame_hw = kept[0].frame_hw if kept else (0, 0)
    m = concat_months(kept, frame_hw)
    nodes = pd.read_parquet(cfg.nodes_dir / month / NODES_TABLE)
    nodes = nodes[(nodes.timestamp >= start) & (nodes.timestamp <= end)].reset_index(drop=True)
    validate_month(m, nodes, frame_hw)
    summary = {"month": month, "window": _window(year, mon, cfg), "frames": int(len(m.frames)), "cells": int(len(m.cells)),
               "untracked_px": int(len(m.untracked)), "missing_xor_px": int(len(m.missing_xor)),
               "seconds": round(sum(c.seconds for c in chunks), 3)}
    write_month(cfg.out / month, m, summary)
    logger.info("%s : %d cartes, %d cellules, %d pixels non suivis", month, summary["frames"], summary["cells"],
                summary["untracked_px"])
    return summary


def _results(units: Sequence[FileUnit], cfg: BuildConfig) -> Iterator[FileChunk]:
    """Morceaux dans l'ordre des fichiers ; au plus workers + 1 fichiers en cours ou terminés non consommés, pour
    que la mémoire du processus principal reste bornée pendant l'écriture d'un mois."""
    if cfg.workers == 0:
        for unit in units:
            yield build_chunk(unit, cfg.tracker_dir)
        return
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=cfg.workers, mp_context=context) as pool:
        todo, running = iter(units), deque()
        for unit in todo:
            running.append(pool.submit(build_chunk, unit, cfg.tracker_dir))
            if len(running) > cfg.workers:
                yield running.popleft().result()
        while running:
            yield running.popleft().result()


def _stream(units: Sequence[FileUnit], cfg: BuildConfig) -> list[dict]:
    """Les morceaux arrivent dans l'ordre des fichiers (pool.map) ; un mois est fini dès son dernier fichier."""
    left = {u.month: sum(v.month == u.month for v in units) for u in units}
    pending: dict[str, list[FileChunk]] = {m: [] for m in left}
    summaries = []
    for result in _results(units, cfg):
        pending[result.month].append(result)
        left[result.month] -= 1
        if left[result.month] == 0:
            summaries.append(finish_month(result.month, pending.pop(result.month), cfg))
    return summaries


def build(cfg: BuildConfig, resume: bool = False, overwrite: bool = False) -> tuple[list[dict], float]:
    """Construit les mois demandés ; retourne (bilans des mois traités, durée en secondes)."""
    months = months_in_window(months_between(cfg.start, cfg.end), cfg.start_time, cfg.end_time)
    _check_inputs(cfg, months)
    prepare_output(cfg.out, resume, overwrite)
    check_run_config(cfg.out, run_config(cfg), resume)
    todo = pending_months(months, cfg)
    if len(todo) < len(months):
        logger.info("%d mois déjà terminés, sautés (reprise)", len(months) - len(todo))
    t0 = time.perf_counter()
    summaries = _stream(file_units(todo, cfg.data_dir, cfg.start_time, cfg.end_time), cfg) if todo else []
    return summaries, time.perf_counter() - t0


def _bytes_written(out: Path, months: Sequence[str]) -> int:
    return sum(f.stat().st_size for m in months for f in (out / m).iterdir() if f.is_file())


def smoke_report(summaries: Sequence[dict], seconds: float, cfg: BuildConfig) -> dict:
    """Débit, taille mesurée et projection sur les 315 597 cartes de 2016-2018."""
    frames = sum(s["frames"] for s in summaries)
    fps = frames / max(seconds, 1e-9)
    per_frame = _bytes_written(cfg.out, [s["month"] for s in summaries]) / max(frames, 1)
    return {"workers": cfg.workers, "frames": frames, "cells": sum(s["cells"] for s in summaries),
            "seconds": round(seconds, 2), "frames_per_s": round(fps, 3),
            "projected_hours_full": round(FULL_RUN_FRAMES / fps / 3600, 2) if frames else None,
            "bytes_per_frame": round(per_frame, 1), "projected_gb_full": round(per_frame * FULL_RUN_FRAMES / 1e9, 2),
            "peak_rss_mb": peak_rss_mb()}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", required=True, help="premier mois YYYY-MM")
    p.add_argument("--end", required=True, help="dernier mois YYYY-MM")
    p.add_argument("--tracker-dir", type=Path, required=True)
    p.add_argument("--nodes-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--start-time", help="début ISO (restreint les mois)")
    p.add_argument("--end-time", help="fin ISO (restreint les mois)")
    p.add_argument("--smoke-report", type=Path, help="écrit le débit, la taille et la projection (JSON)")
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
        cfg = BuildConfig(tracker_dir=a.tracker_dir, nodes_dir=a.nodes_dir, out=a.out, data_dir=a.data_dir,
                          start=datetime.strptime(a.start, "%Y-%m"), end=datetime.strptime(a.end, "%Y-%m"),
                          workers=a.workers, start_time=parse_time(a.start_time), end_time=parse_time(a.end_time))
    except ValueError as exc:
        parser.error(str(exc))
    summaries, seconds = build(cfg, a.resume, a.overwrite)
    report = smoke_report(summaries, seconds, cfg)
    logger.info("bilan : %s", report)
    if a.smoke_report:
        a.smoke_report.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(a.smoke_report, json.dumps(report, indent=2).encode())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
