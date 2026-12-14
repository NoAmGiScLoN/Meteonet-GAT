"""Pas d'optimisation, validation et points de reprise du prévisionniste (E9), utilisés par gat_train.

Un pas est écarté (poids inchangés, compté) si la norme du gradient est non finie ou si elle dépasse spike_factor ×
la médiane des dernières normes ; au-delà de MAX_CONSECUTIVE_SKIPS pas écartés de suite, le run s'arrête (les poids
ne bougent plus). Un lot sans aucune carte de pluie cible est passé sans être compté. Les poids sont copiés en
mémoire tous les SNAPSHOT_EVERY pas et restaurés si un pas les rend non finis.

Par horizon k, le journal donne la NRMSE médiane par carte (nrmse_k), le score médian √objectif (score_k, égal à
nrmse_k sans pénalité de masse), le rapport de masse médian (mass_k) et les CSI moyens à 1 et 10 mm/h (csi1_k,
csi10_k), comme gat_eval. best.pt suit score_k à l'horizon : un modèle qui efface la pluie n'y gagne plus.
"""
from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import torch

from gat_batch import LatentStats
from gat_data import TrainWindowConfig, WindowSample
from gat_model import Forecaster
from gat_rollout import FrameRecord, window_losses
from train_guard import SNAPSHOT_EVERY, SkipCounter, Snapshot, is_spike

MAX_CONSECUTIVE_SKIPS = 50


@dataclass(frozen=True)
class StepSettings:
    clip: float
    spike_factor: float
    rollout: bool
    mass_weight: float = 0.0


@dataclass
class Guard:
    """État mutable des garde-fous de la boucle."""
    norms: deque
    skips: SkipCounter
    snapshot: Snapshot


def _stat(values: Iterable[float], reduce: Callable[[list[float]], float]) -> float:
    kept = [v for v in values if math.isfinite(v)]
    return float(reduce(kept)) if kept else float("nan")


def median_nrmse(records: Iterable[FrameRecord], horizon: int) -> float:
    """Médiane des NRMSE par carte (racine de la perte) à l'horizon donné, NaN sans carte notée."""
    return _stat((math.sqrt(r.loss) for r in records if r.horizon == horizon and math.isfinite(r.loss)), np.median)


def frame_summary(records: Sequence[FrameRecord], horizons: Iterable[int]) -> dict[str, float]:
    """Par horizon : nrmse_k et score_k (médianes de √perte et √objectif), mass_k (rapport de masse médian), csi1_k
    et csi10_k (moyennes) ; cartes sans pluie cible écartées."""
    row: dict[str, float] = {}
    for k in dict.fromkeys(horizons):
        at = [r for r in records if r.horizon == k and math.isfinite(r.loss)]
        row.update({f"nrmse_k{k}": median_nrmse(at, k),
                    f"score_k{k}": _stat((math.sqrt(r.objective) for r in at if math.isfinite(r.objective)), np.median),
                    f"mass_k{k}": _stat((r.mass_ratio for r in at), np.median),
                    f"csi1_k{k}": _stat((r.csi_1 for r in at), np.mean),
                    f"csi10_k{k}": _stat((r.csi_10 for r in at), np.mean)})
    return row


def _skip(guard: Guard, row: dict, reason: str) -> dict:
    guard.skips.hit()
    if guard.skips.consecutive >= MAX_CONSECUTIVE_SKIPS:
        raise RuntimeError(f"{guard.skips.consecutive} pas écartés de suite (dernier : {reason}) : arrêt")
    return {**row, "skipped": reason}


def _clock(device: torch.device) -> float:
    """Horloge après synchronisation du GPU (les noyaux CUDA sont asynchrones)."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def _params_finite(model: torch.nn.Module) -> bool:
    return all(bool(torch.isfinite(p).all()) for p in model.parameters())


def train_step(model: Forecaster, opt: torch.optim.Optimizer, samples: Sequence[WindowSample],
               wcfg: TrainWindowConfig, stats: LatentStats, lut5: torch.Tensor, device: torch.device,
               settings: StepSettings, guard: Guard, step: int) -> dict:
    """Un pas sur un lot de fenêtres ; retourne la ligne de journal (perte, NRMSE médianes, norme, écarté)."""
    model.train()
    opt.zero_grad(set_to_none=True)
    if step % SNAPSHOT_EVERY == 1 or not guard.snapshot.ready:
        guard.snapshot.take(model, opt)
    t0 = _clock(device)
    result = window_losses(model, samples, wcfg, stats, lut5, device, settings.rollout, settings.mass_weight)
    t1 = _clock(device)
    row = {"loss": float("nan"), "n_frames": result.n_frames, "grad_norm": float("nan"), "skipped": "",
           "forward_s": round(t1 - t0, 3), "backward_s": 0.0}
    summary = frame_summary(result.records, (1, wcfg.horizon))
    row.update({key: summary[key] for k in dict.fromkeys((1, wcfg.horizon)) for key in (f"nrmse_k{k}", f"mass_k{k}")})
    if result.loss is None:
        return {**row, "skipped": "sans pluie"}
    result.loss.backward()
    norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), settings.clip))
    row.update(loss=float(result.loss.detach()), grad_norm=norm, backward_s=round(_clock(device) - t1, 3))
    if not math.isfinite(norm) or is_spike(norm, guard.norms, settings.spike_factor):
        opt.zero_grad(set_to_none=True)
        return _skip(guard, row, "gradient non fini" if not math.isfinite(norm) else "pic de gradient")
    opt.step()
    if not _params_finite(model):
        guard.snapshot.restore(model, opt)
        return _skip(guard, row, "poids non finis (instantané restauré)")
    guard.norms.append(norm)
    guard.skips.ok()
    return row


def validate(model: Forecaster, batches: Iterable[Sequence[WindowSample]], wcfg: TrainWindowConfig,
             stats: LatentStats, lut5: torch.Tensor, device: torch.device, mass_weight: float = 0.0) -> dict:
    """frame_summary à 5 min et à l'horizon, déroulé compris, sur les fenêtres de validation."""
    model.eval()
    records: list[FrameRecord] = []
    with torch.no_grad():
        for samples in batches:
            records += window_losses(model, samples, wcfg, stats, lut5, device, True, mass_weight).records
    finite = [r for r in records if math.isfinite(r.loss)]
    return {"n_frames": len(finite), **frame_summary(finite, (1, wcfg.horizon))}
