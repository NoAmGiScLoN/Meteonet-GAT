"""Lecture des cartes d'un fichier npz MeteoNet une à une, en mémoire constante (jeu de nœuds).

frame_stream.iter_frames charge `data.npy` en entier (2,55 Go décompressés par fichier) : trop pour plusieurs
processus sur le Jetson (7,3 Go partagés). Ici le membre `data.npy` est décompressé séquentiellement depuis
l'archive zip et chaque carte est lue puis rendue en lecture seule ; les cartes avant la fenêtre sont lues et
jetées (la décompression deflate est séquentielle), la lecture s'arrête après la fin de la fenêtre.

Contrôles faits à l'appel (pas au premier élément) : bornes, fichier lisible, dates strictement croissantes sur la
grille de step_min (première date comprise, comme frame_stream), en-tête de `data` int16 (n, h, w) cohérent avec
les dates. Le CRC zip n'est vérifié que si le membre est lu jusqu'au bout ; une corruption dans la partie lue lève
FileFormatError. Les cartes manquantes ne sont signalées que par les pixels -1 (`miss_dates` n'est pas lu).
"""
from __future__ import annotations

import pickle  # nosec B403 : seulement pour reconnaître l'erreur de dépickling des dates locales
import zipfile
import zlib
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import BinaryIO

import numpy as np

from frame_stream import DEFAULT_STEP_MIN, check_step

DATA_MEMBER = "data.npy"
_READ_ERRORS = (zipfile.BadZipFile, zlib.error, EOFError, pickle.UnpicklingError)


class FileFormatError(ValueError):
    """Fichier npz MeteoNet inattendu : archive illisible, membre absent, en-tête invalide ou données tronquées."""


def read_dates(path: Path) -> list[datetime]:
    """Horodatages du fichier (membre `dates`, objets datetime : pickle de données locales du projet)."""
    try:
        with np.load(path, allow_pickle=True) as npz:  # nosec B301 : fichiers MeteoNet locaux
            if "dates" not in npz.files:
                raise FileFormatError(f"{path.name} : membre `dates` absent")
            return list(npz["dates"])
    except (*_READ_ERRORS, AttributeError, ValueError) as exc:
        if isinstance(exc, FileFormatError):
            raise
        raise FileFormatError(f"{path.name} : archive npz illisible ({exc})") from exc


def _check_times(path: Path, dates: list[datetime], step_min: int) -> None:
    if dates and (dates[0].second or dates[0].microsecond or dates[0].minute % step_min):
        raise ValueError(f"{path.name} : première carte {dates[0]} hors de la grille de {step_min} min")
    for previous, current in zip(dates, dates[1:]):
        try:
            check_step(previous, current, step_min)
        except ValueError as exc:
            raise ValueError(f"{path.name} : {exc}") from exc


def _read_header(path: Path, fh: BinaryIO, n_dates: int) -> tuple[np.dtype, tuple[int, int]]:
    version = np.lib.format.read_magic(fh)
    if version == (1, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(fh)
    elif version == (2, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_2_0(fh)
    else:
        raise FileFormatError(f"{path.name} : version npy {version} non prise en charge")
    if dtype.kind != "i" or dtype.itemsize != 2 or len(shape) != 3 or fortran:
        raise FileFormatError(f"{path.name} : `data` doit être int16 (n, h, w) en ordre C "
                              f"(reçu {dtype}, forme {shape}, fortran={fortran})")
    if shape[0] != n_dates:
        raise FileFormatError(f"{path.name} : {shape[0]} cartes pour {n_dates} dates")
    return dtype, (shape[1], shape[2])


def _open_data(path: Path, archive: zipfile.ZipFile) -> BinaryIO:
    if DATA_MEMBER not in archive.namelist():
        raise FileFormatError(f"{path.name} : membre `{DATA_MEMBER}` absent")
    return archive.open(DATA_MEMBER)


def _read_exact(path: Path, fh: BinaryIO, buffer: bytearray) -> None:
    view, filled = memoryview(buffer), 0
    while filled < len(buffer):
        n = fh.readinto(view[filled:])
        if not n:
            raise FileFormatError(f"{path.name} : `data` tronqué ({filled}/{len(buffer)} octets d'une carte)")
        filled += n


def _window(dates: list[datetime], start: datetime | None, end: datetime | None) -> tuple[int, int]:
    lo = 0 if start is None else next((i for i, t in enumerate(dates) if t >= start), len(dates))
    hi = len(dates) if end is None else next((i for i, t in enumerate(dates) if t > end), len(dates))
    return lo, hi


def _frames(path: Path, dates: list[datetime], lo: int, hi: int) -> Iterator[tuple[datetime, np.ndarray]]:
    try:
        with zipfile.ZipFile(path) as archive, _open_data(path, archive) as fh:
            dtype, hw = _read_header(path, fh, len(dates))
            skipped = bytearray(hw[0] * hw[1] * dtype.itemsize)  # tampon réutilisé pour les cartes sautées
            for i in range(hi):
                if i < lo:
                    _read_exact(path, fh, skipped)
                    continue
                payload = bytearray(len(skipped))  # tampon neuf : chaque carte rendue reste indépendante
                _read_exact(path, fh, payload)
                R = np.frombuffer(payload, dtype=dtype).reshape(hw).astype(np.int16, copy=False)  # big-endian : copie
                R.setflags(write=False)
                yield dates[i], R
    except _READ_ERRORS as exc:
        raise FileFormatError(f"{path.name} : lecture de `{DATA_MEMBER}` impossible ({exc})") from exc


def iter_file_frames(path: Path, start: datetime | None = None, end: datetime | None = None,
                     step_min: int = DEFAULT_STEP_MIN) -> Iterator[tuple[datetime, np.ndarray]]:
    """(t, R) pour chaque carte du fichier dans [start, end] (bornes incluses) ; R int16 (h, w) en lecture seule.

    Les contrôles sont faits à l'appel ; une fenêtre vide ne lit pas `data`.
    """
    path = Path(path)
    if step_min < 1:
        raise ValueError(f"step_min doit être >= 1 (reçu {step_min})")
    if start is not None and end is not None and start > end:
        raise ValueError(f"start {start} postérieur à end {end}")
    dates = read_dates(path)
    _check_times(path, dates, step_min)
    try:
        with zipfile.ZipFile(path) as archive, _open_data(path, archive) as fh:
            _read_header(path, fh, len(dates))
    except _READ_ERRORS as exc:
        raise FileFormatError(f"{path.name} : en-tête de `{DATA_MEMBER}` illisible ({exc})") from exc
    lo, hi = _window(dates, start, end)
    return _frames(path, dates, lo, hi) if lo < hi else iter(())
