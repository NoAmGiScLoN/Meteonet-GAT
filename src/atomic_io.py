"""Écritures atomiques : fichier temporaire voisin unique, fsync du contenu, os.replace, fsync du répertoire.

Un lecteur voit soit l'ancien fichier, soit le nouveau, jamais un fichier partiel ; en cas d'échec le temporaire est
supprimé et l'ancien fichier reste intact. Utilisé par le tracker v2 (track_run) et le jeu de nœuds (node_store).
"""
from __future__ import annotations

import os
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd


def fsync_dir(path: Path) -> None:
    """fsync d'un répertoire, au mieux : certaines plateformes refusent d'ouvrir un répertoire."""
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def _write_with(path: Path, writer: Callable[[BinaryIO], object]) -> None:
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with open(tmp, "wb") as fh:
            writer(fh)
            fh.flush()
            os.fsync(fh.fileno())  # erreurs d'E/S propagées : rien n'est publié sans contenu sur disque
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    fsync_dir(path.parent)


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    """Écrit payload dans path de façon atomique."""
    _write_with(path, lambda fh: fh.write(payload))


def atomic_parquet(table: pd.DataFrame, path: Path) -> None:
    """Écrit table en parquet (sans index) de façon atomique."""
    _write_with(path, lambda fh: table.to_parquet(fh, index=False))


def atomic_npy(path: Path, arr: np.ndarray) -> None:
    """np.save via un descripteur ouvert : pas de suffixe .npy ajouté au temporaire, pickle interdit."""
    _write_with(path, lambda fh: np.save(fh, arr, allow_pickle=False))
