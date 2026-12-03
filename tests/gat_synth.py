"""Cartes de nœuds synthétiques (FrameNodes) pour les tests du prévisionniste."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from window_data import GLOBAL_COLUMNS, FrameNodes

LATENT_DIM = 4


def node_frame(tracks: Sequence[int], centers: Sequence[tuple[float, float]], k: Sequence[int],
               velocity: Sequence[tuple[float, float]] | None = None,
               links: tuple[Sequence[int], Sequence[int], Sequence[float]] = ((), (), ()),
               seed: int = 0, t: str = "2016-01-10 06:00") -> FrameNodes:
    """Carte de nœuds : centres (x, y) en pixels, K sources par nœud autour du centre, vitesses (v_x, v_y) en px/pas,
    liens (enfant, piste parente, part)."""
    n, k = len(tracks), np.asarray(k, dtype=np.int64)
    velocity = [(0.0, 0.0)] * n if velocity is None else velocity
    sources = np.zeros((n, int(k.max()) if n else 0, 8), dtype=np.float32)
    glob = np.zeros((n, len(GLOBAL_COLUMNS)), dtype=np.float32)
    latent = np.zeros((n, LATENT_DIM), dtype=np.float32)
    for i, ((x, y), (vx, vy)) in enumerate(zip(centers, velocity)):
        rng = np.random.default_rng([seed, int(tracks[i])])  # un tirage par piste : ajouter un nœud ne change rien
        latent[i] = rng.normal(size=LATENT_DIM)
        s = sources[i, :k[i]]
        s[:, 0] = x + rng.normal(0, 3, k[i])
        s[:, 1] = y + rng.normal(0, 3, k[i])
        s[:, 2] = rng.uniform(0, 3, k[i])
        s[:, 3:5] = rng.uniform(0, 2, (k[i], 2))
        s[:, 5] = rng.uniform(-1.5, 1.5, k[i])
        s[:, 7] = rng.uniform(-1, 3, k[i])
        glob[i] = [y, x, vy, vx, np.log(100.0), 20.0, 80.0, 0.0, 0.0, k[i]]
    child, parent, share = (np.asarray(a) for a in links)
    return FrameNodes(t=pd.Timestamp(t), month=f"{pd.Timestamp(t):%Y-%m}", rows=np.arange(n, dtype=np.int64),
                      track_id=np.asarray(tracks, dtype=np.int64),
                      latent=latent, sources=sources, n_src=k,
                      globals=glob, link_child=child.astype(np.int64), link_parent=parent.astype(np.int64),
                      link_share=share.astype(np.float32))
