"""E8 : contrôle indépendant du jeu de nœuds et tables d'archive.

Chaque mois est rouvert et revalidé contre le tracker (node_store.validate_month), puis on écrit :
  months.csv (cartes, nœuds, sources, K = 0, temps), k_by_class.csv (K par classe de taille),
  latent_dims.csv (moyenne, écart type, |max| par dimension latente), sources_quantiles.csv (colonnes brutes,
  sur un échantillon fixe de SAMPLE_PER_MONTH sources par mois).
  PYTHONPATH=src python archive/E8_node_dataset/node_stats.py results/11_nodes results/09_tracking_v2 \
      archive/E8_node_dataset/results
"""
from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

FRAME_HW = (565, 784)
SIZE_EDGES = [0, 50, 200, 1000, 5000, 10**9]
SIZE_LABELS = ["35-49", "50-199", "200-999", "1000-4999", ">=5000"]
SOURCE_COLUMNS = ["X", "Y", "A", "a", "b", "theta", "unused_tau", "w"]
SAMPLE_PER_MONTH = 200_000
SEED = 0


def k_by_class(K: np.ndarray, area: np.ndarray, cap: int) -> pd.DataFrame:
    """Distribution de K par classe de taille (pixels), avec la part au plafond."""
    cls = pd.cut(area, SIZE_EDGES, right=False, labels=SIZE_LABELS)
    g = pd.DataFrame({"K": K, "class": cls}).groupby("class", observed=False).K
    table = g.agg(cells="count", min="min", median="median", mean="mean", max="max")
    table["at_cap"] = g.apply(lambda k: int((k == cap).sum()))
    return table.reset_index().astype({"class": str})


@dataclass(frozen=True)
class LatentMoments:
    """Moments par dimension, cumulés mois par mois en float64."""
    n: int
    total: np.ndarray
    squares: np.ndarray
    abs_max: np.ndarray

    @classmethod
    def empty(cls, dim: int) -> LatentMoments:
        return cls(0, np.zeros(dim), np.zeros(dim), np.zeros(dim))

    def add(self, latent: np.ndarray) -> LatentMoments:
        x = np.asarray(latent, dtype=np.float64)
        abs_max = np.maximum(self.abs_max, np.abs(x).max(0)) if len(x) else self.abs_max
        return LatentMoments(self.n + len(x), self.total + x.sum(0), self.squares + (x ** 2).sum(0), abs_max)

    def table(self) -> pd.DataFrame:
        mean = self.total / self.n
        std = np.sqrt(np.maximum(self.squares / self.n - mean ** 2, 0.0))
        return pd.DataFrame({"dim": np.arange(len(mean)), "mean": mean, "std": std, "abs_max": self.abs_max,
                             "always_zero": self.abs_max == 0})


def source_quantiles(sources: np.ndarray) -> pd.DataFrame:
    """Quantiles des 8 colonnes brutes (la colonne 6, tau, est inutilisée en diff7)."""
    frame = pd.DataFrame(np.asarray(sources), columns=SOURCE_COLUMNS)
    return frame.describe(percentiles=[0.01, 0.5, 0.99]).T


def _sample(sources: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    idx = rng.choice(len(sources), size=min(SAMPLE_PER_MONTH, len(sources)), replace=False)
    return np.asarray(sources[np.sort(idx)])


def main(out: Path, track: Path, dest: Path) -> None:
    from node_crops import load_tracked
    from node_store import month_dirs, open_month, validate_month
    from source_encoder import EncoderConfig

    rc = json.loads((out / "run_config.json").read_text())
    cfg, dim = EncoderConfig(**rc["encoder"]["config"]), rc["latent"]["dim"]
    rng, moments = np.random.default_rng(SEED), LatentMoments.empty(dim)
    months, Ks, areas, samples = [], [], [], []
    for d in month_dirs(out):
        m = open_month(d, latent_dim=dim)
        validate_month(m, load_tracked(track / d.name), FRAME_HW, cfg, dim)
        moments = moments.add(m.latent)
        Ks.append(m.nodes.K.to_numpy())
        areas.append(m.nodes.area_px.to_numpy())
        samples.append(_sample(m.sources, rng))
        months.append(json.loads((d / "month_summary.json").read_text()))
        logger.info("%s validé : %d nœuds", d.name, len(m.nodes))
    dest.mkdir(parents=True, exist_ok=True)
    cols = ["month", "frames", "nodes", "sources", "k_zero", "k_mean", "encode_s", "wait_s"]
    pd.DataFrame(months)[cols].to_csv(dest / "months.csv", index=False)
    k_by_class(np.concatenate(Ks), np.concatenate(areas), cfg.cap).to_csv(dest / "k_by_class.csv", index=False)
    moments.table().to_csv(dest / "latent_dims.csv", index=False)
    source_quantiles(np.concatenate(samples)).to_csv(dest / "sources_quantiles.csv")
    logger.info("%d mois, %d nœuds -> %s", len(months), moments.n, dest)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
