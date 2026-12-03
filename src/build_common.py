"""Outils communs aux constructeurs mensuels (jeu de nœuds E8, magasin de cibles E9), sans torch.

Les processus de lecture des constructeurs n'importent que des modules CPU : importer torch dans chacun coûterait
plusieurs centaines de Mo de mémoire résidente sur le Jetson.
"""
from __future__ import annotations

import json
import logging
import resource
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from cell_join import FileUnit
from frame_stream import list_files
from track_run import month_window

logger = logging.getLogger("build_common")
FULL_RUN_FRAMES = 315_597  # cartes 2016-2018 (E6)


def month_label(year: int, month: int) -> str:
    return f"{year}-{month:02d}"


def check_disjoint(out: Path, inputs: dict[str, Path]) -> None:
    """--out ne doit ni contenir ni être contenu dans une entrée : --overwrite efface tout le dossier de sortie."""
    o = Path(out).resolve()
    for name, path in inputs.items():
        q = Path(path).resolve()
        if o == q or o in q.parents or q in o.parents:
            raise ValueError(f"--out {out} recouvre l'entrée {name} {path} : refusé (--overwrite l'effacerait)")


def tracker_provenance(tracker_dir: Path) -> dict:
    """Configuration et SHA git du tracker (run_config.json de track_run) : comparés à la reprise."""
    config = json.loads((Path(tracker_dir) / "run_config.json").read_text())
    return {"tracker": config.get("tracker"), "git_sha": config.get("provenance", {}).get("git_sha")}


def months_in_window(months: Sequence[tuple[int, int]], start_time: datetime | None,
                     end_time: datetime | None) -> list[tuple[int, int]]:
    """Mois dont la fenêtre (start_time / end_time) n'est pas vide ; les autres sont écartés avec un message."""
    kept = [(y, m) for y, m in months if (lambda w: w[0] <= w[1])(month_window(y, m, start_time, end_time))]
    dropped = [month_label(*m) for m in months if m not in kept]
    if dropped:
        logger.info("mois hors de la fenêtre --start-time / --end-time, écartés : %s", dropped)
    if not kept:
        raise ValueError("aucun mois dans la fenêtre demandée")
    return kept


def file_units(months: Sequence[tuple[int, int]], data_dir: Path, start_time: datetime | None,
               end_time: datetime | None) -> list[FileUnit]:
    """Fichiers npz de chaque mois, restreints à la fenêtre ; FileNotFoundError si un mois n'a aucun fichier."""
    units = []
    for year, month in months:
        start, end = month_window(year, month, start_time, end_time)
        files = list_files(data_dir, start, end)
        if not files:
            raise FileNotFoundError(f"aucun fichier npz pour {month_label(year, month)} dans {data_dir}")
        units += [FileUnit(path=p, month=month_label(year, month), start=start, end=end) for p in files]
    return units


def parse_time(text: str | None) -> datetime | None:
    if not text:
        return None
    t = datetime.fromisoformat(text)
    if t.tzinfo is not None:
        raise ValueError(f"heure sans fuseau attendue (UTC implicite des données), reçu {text}")
    return t


def peak_rss_mb() -> dict[str, float]:
    """Pic de mémoire résidente du processus principal et des processus de lecture terminés (Mo)."""
    scale = 1 / 2 ** 20 if Path("/System").exists() else 1 / 1024  # macOS : octets ; Linux : Ko
    return {"main": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale, 1),
            "workers_max": round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * scale, 1)}
