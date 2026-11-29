"""Évaluation du prévisionniste (E9) sur un split : références (persistance, advection, plancher de l'encodeur).

Fenêtres d'évaluation : burn_in cartes d'historique, n_origins origines consécutives, h_max cartes après la dernière
origine ; elles se suivent au pas n_origins, donc chaque carte d'un segment assez long est une origine une fois.
Pour chaque origine j et horizon k (pas de 5 min), la cible est la carte j + k restreinte aux cellules qui descendent
d'une cellule de j (les cellules nées entre j et j + k sont ignorées, comme les non suivies et les manquants).
Sorties : frames.csv (une ligne par fenêtre, origine, méthode, horizon), cells.csv (NRMSE de chaque cellule cible
dans sa fenêtre, classe de taille), summary.csv, run_config.json.

  PYTHONPATH=src python src/gat_eval.py --targets results/12_targets --nodes results/11_nodes \\
      --tracker results/09_tracking_v2 --split val --out results/13_gat/baselines_val --device cuda
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from atomic_io import atomic_write_bytes
from data_split import SplitConfig, benchmark_days, default_benchmark_paths, excluded_days
from gat_baselines import METHODS, predictions
from image_loss import cell_scores, frame_scores, pack_sources, render_frames
from profile_lut import LogWLutSpec, load_or_build_logw_lut
from seq_windows import WindowConfig, frame_segments, load_frame_times, make_windows
from target_frames import TargetSource
from track_run import git_sha
from window_data import FrameNodes, NodeSource, descent_masks

logger = logging.getLogger("gat_eval")
ROOT = Path(__file__).resolve().parent.parent
SIZE_EDGES = [0, 50, 200, 1000, 5000, np.inf]
SIZE_LABELS = ["35-49", "50-199", "200-999", "1000-4999", ">=5000"]
THRESHOLDS = (1.0, 10.0)
LOG_EVERY = 200


@dataclass(frozen=True)
class EvalConfig:
    burn_in: int = 6
    n_origins: int = 12
    horizons: tuple[int, ...] = (1, 3, 6)

    def __post_init__(self) -> None:
        if self.burn_in < 1 or self.n_origins < 1 or not self.horizons or min(self.horizons) < 1:
            raise ValueError("burn_in, n_origins et horizons >= 1 requis")

    def window(self) -> WindowConfig:
        """Longueur burn_in + h_max − 1 + n_origins, pas n_origins (le « burn_in » de WindowConfig = longueur − pas)."""
        h_max = max(self.horizons)
        return WindowConfig(length=self.burn_in + h_max - 1 + self.n_origins, burn_in=self.burn_in + h_max - 1)

    def origins(self) -> range:
        return range(self.burn_in - 1, self.burn_in - 1 + self.n_origins)


def load_lut(lut_dir: Path, device: torch.device) -> torch.Tensor:
    """Table de profils diff7 (même clé que l'encodeur E7), (1, 1, n_tau, n_w, n_r) sur device."""
    return load_or_build_logw_lut(LogWLutSpec(), Path(lut_dir))["lut"][None, None].to(device)


def eval_windows(target_root: Path, split: str, ecfg: EvalConfig, excluded: frozenset) -> pd.DataFrame:
    segments = frame_segments(load_frame_times(target_root), SplitConfig(), excluded)
    return make_windows(segments[segments.split == split], ecfg.window())


def size_class(area: np.ndarray) -> np.ndarray:
    """Classe de taille (étiquettes SIZE_LABELS) de chaque aire en pixels."""
    return np.asarray(pd.cut(area, SIZE_EDGES, right=False, labels=SIZE_LABELS).astype(str))


@dataclass
class _CellLog:
    """Scores par cellule : écrits au fil de l'eau dans cells.csv, résumés gardés en tableaux compacts."""
    path: Path
    method: list[np.ndarray]
    horizon: list[np.ndarray]
    size: list[np.ndarray]
    nrmse: list[np.ndarray]

    @classmethod
    def open(cls, path: Path) -> "_CellLog":
        return cls(path=path, method=[], horizon=[], size=[], nrmse=[])

    def add(self, chunk: pd.DataFrame) -> None:
        if chunk.empty:
            return
        chunk.to_csv(self.path, mode="a", header=not self.path.exists(), index=False)
        self.method.append(chunk.method.map(METHODS.index).to_numpy(np.int8))
        self.horizon.append(chunk.horizon.to_numpy(np.int16))
        self.size.append(chunk.size_class.map(SIZE_LABELS.index).to_numpy(np.int8))
        self.nrmse.append(chunk.nrmse.to_numpy(np.float32))

    def table(self) -> pd.DataFrame:
        if not self.nrmse:
            return pd.DataFrame(columns=["method", "horizon", "size_class", "nrmse"])
        return pd.DataFrame({"method": np.array(METHODS)[np.concatenate(self.method)],
                             "horizon": np.concatenate(self.horizon),
                             "size_class": np.array(SIZE_LABELS)[np.concatenate(self.size)],
                             "nrmse": np.concatenate(self.nrmse)})


def _score(frames: Sequence[FrameNodes], j: int, k: int, keep: np.ndarray, targets: TargetSource,
           lut5: torch.Tensor, device: torch.device) -> tuple[list[dict], dict[str, list]]:
    """Scores des références pour l'origine j et l'horizon k : lignes par carte et colonnes par cellule."""
    target = targets.frame(frames[j + k].t, keep)
    pred = predictions(frames, j, k, keep)
    rec = render_frames(*pack_sources([pred[m] for m in METHODS], device), target.rate.shape, lut5)
    T = torch.as_tensor(target.rate, device=device)[None].expand_as(rec)
    V = torch.as_tensor(target.valid, device=device)[None].expand_as(rec)
    base = {"origin": frames[j].t, "horizon": k, "n_cells": int(keep.sum())}
    frame_rows = [{**base, "method": m, **s} for m, s in zip(METHODS, frame_scores(rec, T, V, THRESHOLDS))]
    rec_np = rec.detach().cpu().numpy()
    areas = np.array([int(w[2].sum()) for w in target.cell_windows], dtype=np.int64)
    classes = size_class(areas) if len(areas) else np.zeros(0, dtype=str)
    cells: dict[str, list] = {"method": [], "area": [], "size_class": [], "nrmse": []}
    for b, m in enumerate(METHODS):
        cells["method"] += [m] * len(areas)
        cells["area"] += areas.tolist()
        cells["size_class"] += classes.tolist()
        cells["nrmse"] += cell_scores(rec_np[b], target.rate, target.valid, target.cell_windows)
    return frame_rows, {**cells, "origin": [frames[j].t] * len(cells["nrmse"]), "horizon": [k] * len(cells["nrmse"])}


def _score_window(frames: Sequence[FrameNodes], ecfg: EvalConfig, targets: TargetSource, lut5: torch.Tensor,
                  device: torch.device) -> tuple[list[dict], pd.DataFrame]:
    tracks = [f.track_id for f in frames]
    links = [(f.link_child, f.link_parent, f.link_share) for f in frames]
    h_max = max(ecfg.horizons)
    frame_rows, cell_parts = [], []
    for j in ecfg.origins():
        masks = descent_masks(tracks, links, j, h_max)  # une seule traversée de la lignée pour tous les horizons
        for k in ecfg.horizons:
            fr, cells = _score(frames, j, k, masks[k - 1], targets, lut5, device)
            frame_rows += fr
            cell_parts.append(pd.DataFrame(cells))
    return frame_rows, pd.concat(cell_parts, ignore_index=True) if cell_parts else pd.DataFrame()


def summarize(frames: pd.DataFrame, cells: pd.DataFrame) -> pd.DataFrame:
    """Par méthode et horizon : NRMSE par carte (médiane, moyenne), CSI moyens, cartes sans pluie observée (nombre
    et masse prédite moyenne : fausse alarme que la NRMSE ne voit pas), médiane par cellule et classe de taille."""
    keys = ["method", "horizon"]
    scored = frames.dropna(subset=["nrmse"])
    agg = {"n_frames": ("nrmse", "size"), "nrmse_median": ("nrmse", "median"), "nrmse_mean": ("nrmse", "mean")}
    agg.update({f"csi_{t:g}_mean": (f"csi_{t:g}", "mean") for t in THRESHOLDS})
    table = scored.groupby(keys).agg(**agg)
    dry = frames[frames.target_mass == 0].groupby(keys).agg(n_dry_frames=("pred_mass", "size"),
                                                            dry_pred_mass_mean=("pred_mass", "mean"))
    table = table.join(dry, how="outer")
    table["n_dry_frames"] = table.n_dry_frames.fillna(0).astype(int)
    if len(cells):
        by_class = cells.dropna(subset=["nrmse"]).pivot_table(index=keys, columns="size_class", values="nrmse",
                                                               aggfunc="median")
        table = table.join(by_class.add_prefix("cell_nrmse_median_"))
    return table.reset_index()


def evaluate(args: argparse.Namespace, ecfg: EvalConfig, cell_log: _CellLog) -> tuple[pd.DataFrame, int]:
    """Scores par carte de toutes les fenêtres du split ; les scores par cellule vont dans cell_log."""
    device = torch.device(args.device)
    excluded = frozenset() if args.no_exclusion else excluded_days(
        benchmark_days(default_benchmark_paths(ROOT)), SplitConfig())
    windows = eval_windows(args.targets, args.split, ecfg, excluded)
    if args.max_windows is not None and len(windows) > args.max_windows:
        windows = windows.sample(n=args.max_windows, random_state=args.seed).sort_values("start", ignore_index=True)
    lut5 = load_lut(args.lut_dir, device)
    nodes = NodeSource(args.nodes, args.tracker, latent_dims=np.zeros(0, dtype=np.int64))
    targets = TargetSource(args.targets)
    frame_parts = []
    t0 = time.perf_counter()
    for w, start in enumerate(windows.start):
        rows, cells = _score_window(nodes.window(start, ecfg.window().length), ecfg, targets, lut5, device)
        frame_parts.append(pd.DataFrame(rows).assign(window=w))
        cell_log.add(cells.assign(window=w) if len(cells) else cells)
        if (w + 1) % LOG_EVERY == 0:
            logger.info("%d/%d fenêtres (%.0f s)", w + 1, len(windows), time.perf_counter() - t0)
    frames = pd.concat(frame_parts, ignore_index=True) if frame_parts else pd.DataFrame()
    return frames, len(windows)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--targets", type=Path, required=True)
    p.add_argument("--nodes", type=Path, required=True)
    p.add_argument("--tracker", type=Path, required=True)
    p.add_argument("--split", choices=("train", "val", "test"), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--lut-dir", type=Path, default=ROOT / "results" / "03_variable_sources")
    p.add_argument("--burn-in", type=int, default=EvalConfig.burn_in)
    p.add_argument("--n-origins", type=int, default=EvalConfig.n_origins)
    p.add_argument("--horizons", type=int, nargs="+", default=list(EvalConfig.horizons))
    p.add_argument("--max-windows", type=int, help="tirage de fenêtres (graine --seed) pour un essai rapide")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-exclusion", action="store_true", help="n'exclut pas les jours du benchmark E5 (tests)")
    p.add_argument("--overwrite", action="store_true")
    return p


def _replace_dir(partial: Path, out: Path) -> None:
    """Remplace out par partial une fois l'évaluation réussie (une évaluation interrompue ne détruit rien)."""
    if out.exists():
        shutil.rmtree(out)
    partial.rename(out)


def main(argv: Sequence[str] | None = None) -> int:
    """Point d'entrée CLI ; retourne 0 en cas de succès."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    parser = build_parser()
    a = parser.parse_args(argv)
    try:
        ecfg = EvalConfig(burn_in=a.burn_in, n_origins=a.n_origins, horizons=tuple(sorted(set(a.horizons))))
    except ValueError as exc:
        parser.error(str(exc))
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("--device cuda demandé mais CUDA est indisponible")
    if a.out.exists() and any(a.out.iterdir()) and not a.overwrite:
        raise FileExistsError(f"{a.out} n'est pas vide : utiliser --overwrite")
    partial = a.out.with_name(a.out.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)  # reste d'une évaluation interrompue, jamais la sortie elle-même
    partial.mkdir(parents=True)
    t0 = time.perf_counter()
    cell_log = _CellLog.open(partial / "cells.csv")
    frames, n_windows = evaluate(a, ecfg, cell_log)
    if frames.empty:
        raise ValueError(f"aucune fenêtre d'évaluation dans le split {a.split}")
    seconds = time.perf_counter() - t0
    summary = summarize(frames, cell_log.table())
    for name, table in (("frames.csv", frames), ("summary.csv", summary)):
        atomic_write_bytes(partial / name, table.to_csv(index=False).encode())
    config = {"eval": {**asdict(ecfg), "split": a.split, "max_windows": a.max_windows, "seed": a.seed,
                       "exclusion": not a.no_exclusion, "thresholds": THRESHOLDS},
              "provenance": {"git_sha": git_sha(), "targets": str(a.targets), "nodes": str(a.nodes),
                             "tracker": str(a.tracker), "device": a.device, "windows": n_windows,
                             "seconds": round(seconds, 1)}}
    atomic_write_bytes(partial / "run_config.json", json.dumps(config, indent=2, default=str).encode())
    _replace_dir(partial, a.out)
    logger.info("%d fenêtres en %.0f s\n%s", n_windows, seconds, summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
