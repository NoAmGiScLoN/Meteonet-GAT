"""E9a : tables d'archive des références du prévisionniste, à partir de la sortie de gat_eval.

Lit <in>/frames.csv, cells.csv, summary.csv et run_config.json (copiés du Jetson) et écrit dans <out> :
  summary.csv et run_config.json (copies), paired.csv (différences appariées par carte entre deux méthodes,
  avec un intervalle bootstrap à 95 % rééchantillonné par bloc de jours du split : les fenêtres d'un même bloc se
  chevauchent et ne sont pas indépendantes), by_season.csv (NRMSE par saison
  météorologique de l'origine), cells_by_class.csv (NRMSE par cellule : quartiles et part au-dessus de 1, c'est-à-dire
  pire que ne rien prédire dans la fenêtre de la cellule).
  PYTHONPATH=src python archive/E9_gat_lstm/01_targets_baselines/baseline_stats.py results/13_gat/baselines_val \
      archive/E9_gat_lstm/01_targets_baselines/results
"""
from __future__ import annotations

import logging
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from data_split import SplitConfig, block_of

logger = logging.getLogger(__name__)

INPUTS = ("frames.csv", "cells.csv", "summary.csv", "run_config.json")
COMPARISONS = (("advection", "persistence"), ("encoder", "advection"))
SEASONS = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
           6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}
N_BOOT = 2000
CI = (2.5, 97.5)
SEED = 0


def _blocks(origin: pd.Series) -> np.ndarray:
    """Bloc du split (data_split.block_of) du jour de chaque origine."""
    cfg = SplitConfig()
    days = pd.to_datetime(origin).dt.date
    return np.array([block_of(day, cfg) for day in days], dtype=np.int64)


def _bootstrap_mean(diff: pd.Series, block: np.ndarray, n_boot: int, seed: int) -> tuple[float, float]:
    """Intervalle à 95 % de la moyenne des différences par carte, blocs rééchantillonnés avec remise (estimateur
    de rapport : somme des différences / nombre de cartes des blocs tirés)."""
    per_block = pd.DataFrame({"d": diff.to_numpy(), "b": block}).groupby("b").d.agg(["sum", "count"])
    sums, counts = per_block["sum"].to_numpy(), per_block["count"].to_numpy()
    pick = np.random.default_rng(seed).integers(0, len(sums), size=(n_boot, len(sums)))
    means = sums[pick].sum(1) / counts[pick].sum(1)
    low, high = np.percentile(means, CI)
    return float(low), float(high)


def paired(frames: pd.DataFrame, method: str, reference: str, n_boot: int = N_BOOT,
           seed: int = SEED) -> pd.DataFrame:
    """Par horizon, NRMSE(method) − NRMSE(reference) sur les cartes notées par les deux : moyenne, médiane, part
    des cartes où method fait mieux, intervalle bootstrap de la moyenne. Une carte en double (même fenêtre,
    origine et horizon) lève MergeError."""
    keys = ["window", "origin", "horizon"]
    scored = frames.dropna(subset=["nrmse"])
    a = scored[scored.method == method][keys + ["nrmse"]]
    b = scored[scored.method == reference][keys + ["nrmse"]]
    both = a.merge(b, on=keys, suffixes=("_m", "_r"), validate="one_to_one")
    if len(both) != len(a) or len(both) != len(b):
        logger.warning("%s / %s : %d cartes appariées sur %d et %d notées", method, reference, len(both), len(a),
                       len(b))
    rows = []
    for horizon, g in both.groupby("horizon"):
        diff = g.nrmse_m - g.nrmse_r
        block = _blocks(g.origin)
        low, high = _bootstrap_mean(diff, block, n_boot, seed)
        rows.append({"comparison": f"{method}-{reference}", "horizon": int(horizon), "n_frames": len(g),
                     "n_blocks": len(np.unique(block)),
                     "mean_diff": float(diff.mean()), "median_diff": float(diff.median()),
                     "share_better": float((diff < 0).mean()), "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows)


def by_season(frames: pd.DataFrame) -> pd.DataFrame:
    """NRMSE par carte (nombre, médiane, moyenne) par méthode, horizon et saison de l'origine."""
    scored = frames.dropna(subset=["nrmse"])
    season = pd.to_datetime(scored.origin).dt.month.map(SEASONS)
    table = scored.assign(season=season).groupby(["method", "horizon", "season"]).nrmse.agg(
        n_frames="size", nrmse_median="median", nrmse_mean="mean")
    return table.reset_index()


def cells_by_class(cells: pd.DataFrame) -> pd.DataFrame:
    """NRMSE par cellule cible : nombre, quartiles et part au-dessus de 1, par méthode, horizon et classe."""
    scored = cells.dropna(subset=["nrmse", "horizon"]).astype({"horizon": int})
    table = scored.groupby(["method", "horizon", "size_class"]).nrmse.agg(
        n_cells="size", nrmse_p25=lambda s: s.quantile(0.25), nrmse_median="median",
        nrmse_p75=lambda s: s.quantile(0.75), share_above_1=lambda s: float((s > 1).mean()))
    return table.reset_index()


def main(argv: list[str] | None = None) -> int:
    """Lit la sortie de gat_eval (<in>) et écrit les tables d'archive dans <out>."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        raise SystemExit("usage : baseline_stats.py <sortie gat_eval> <dossier d'archive>")
    src, out = Path(args[0]), Path(args[1])
    missing = [name for name in INPUTS if not (src / name).is_file()]
    if missing:
        raise FileNotFoundError(f"fichiers absents dans {src} : {', '.join(missing)}")
    frames = pd.read_csv(src / "frames.csv")
    cells = pd.read_csv(src / "cells.csv")
    out.mkdir(parents=True, exist_ok=True)
    for name in ("summary.csv", "run_config.json"):
        shutil.copyfile(src / name, out / name)
    pd.concat([paired(frames, m, r) for m, r in COMPARISONS], ignore_index=True).to_csv(
        out / "paired.csv", index=False)
    by_season(frames).to_csv(out / "by_season.csv", index=False)
    cells_by_class(cells).to_csv(out / "cells_by_class.csv", index=False)
    logger.info("tables écrites dans %s", out)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    raise SystemExit(main())
