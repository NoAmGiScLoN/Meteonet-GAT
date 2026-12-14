"""Passage d'un lot de fenêtres dans le prévisionniste (E9) et perte en espace image (D36, D38).

Chaque carte i de la fenêtre entre dans le modèle avec l'état hérité par la lignée ; à partir de burn_in − 1, la
prédiction de i + 1 est rendue et comparée à la cible (i, 1) (pas appris, entrées observées). En déroulé, chaque
origine j de TrainWindowConfig.origins() continue sur ses propres prédictions jusqu'à j + horizon :
- l'entrée du pas suivant est la prédiction (gat_batch.with_motion : vitesse = déplacement prédit, latent gardé) ;
- les pistes gardent leur état (liens identité), sans naissance ni fusion ;
- la porte rendue est le produit des portes du déroulé (une cellule éteinte ne revient pas).
La perte est la moyenne, sur les cartes dont la cible contient de la pluie (les autres sont notées NaN), de
NRMSE² + mass_weight × pénalité de masse (image_loss.mass_penalty). Chaque carte garde aussi son rapport de masse et
ses CSI à 1 et 10 mm/h, pour suivre un modèle qui gagnerait en NRMSE en effaçant la pluie.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from gat_batch import LatentStats, collate, with_motion
from gat_data import TrainWindowConfig, WindowSample
from gat_model import Forecaster, StepOutput
from image_loss import frame_loss, frame_scores, mass_penalty
from track_memory import TrackMemory, identity_links
from variable_source_fit import render_windowed
from window_data import FrameNodes

KIND = "diffusion"


@dataclass(frozen=True)
class FrameRecord:
    window: int
    origin: int
    horizon: int
    loss: float  # NRMSE² de la carte, NaN sans pluie cible
    objective: float = float("nan")  # loss + mass_weight × pénalité de masse (terme optimisé)
    mass_ratio: float = float("nan")  # masse prédite / masse observée (pixels valides)
    csi_1: float = float("nan")
    csi_10: float = float("nan")  # NaN si ni la prédiction ni la cible n'atteignent 10 mm/h


@dataclass(frozen=True, eq=False)
class WindowLosses:
    loss: torch.Tensor | None  # moyenne des objectifs finis, None si aucun
    n_frames: int
    records: tuple[FrameRecord, ...]


def render_step(sources: torch.Tensor, keep: torch.Tensor, frame_hw: tuple[int, int],
                lut5: torch.Tensor) -> torch.Tensor:
    """Cartes (B, H, W) de toutes les sources (B, N, K, 8) pondérées par leur porte."""
    b, n, k, cols = sources.shape
    return render_windowed(sources.reshape(b, n * k, cols), keep.reshape(b, n * k), int(frame_hw[0]),
                           int(frame_hw[1]), KIND, lut5)


class _Scorer:
    """Rend une prédiction, la compare à la cible (origine, horizon) de chaque fenêtre et garde les termes finis."""

    def __init__(self, samples: Sequence[WindowSample], lut5: torch.Tensor, device: torch.device,
                 mass_weight: float = 0.0) -> None:
        if not (math.isfinite(mass_weight) and mass_weight >= 0):
            raise ValueError(f"mass_weight doit être fini et >= 0 : {mass_weight}")
        self.samples, self.lut5, self.device, self.mass_weight = samples, lut5, device, mass_weight
        self.terms: list[torch.Tensor] = []
        self.records: list[FrameRecord] = []

    def add(self, sources: torch.Tensor, keep: torch.Tensor, origin: int, horizon: int) -> None:
        targets = [s.targets[(origin, horizon)] for s in self.samples]
        if not any(bool((t.rate[t.valid] > 0).any()) for t in targets):  # aucune pluie cible : rien à rendre
            self.records += [FrameRecord(w, origin, horizon, float("nan")) for w in range(len(targets))]
            return
        rate = torch.as_tensor(np.stack([t.rate for t in targets]), device=self.device)
        valid = torch.as_tensor(np.stack([t.valid for t in targets]), device=self.device)
        rec = self._render(sources, keep, tuple(rate.shape[1:]))
        losses = frame_loss(rec, rate, valid)
        objective = losses + self.mass_weight * mass_penalty(rec, rate, valid) if self.mass_weight else losses
        self.terms.append(objective[torch.isfinite(objective)])
        values = torch.stack([losses, objective]).detach().cpu().numpy()
        scores = frame_scores(rec.detach(), rate, valid)
        self.records += [FrameRecord(w, origin, horizon, float(loss), float(obj), _ratio(s), s["csi_1"], s["csi_10"])
                         for w, (loss, obj, s) in enumerate(zip(*values, scores))]

    def _render(self, sources: torch.Tensor, keep: torch.Tensor, frame_hw: tuple[int, int]) -> torch.Tensor:
        """Rendu recalculé en passe arrière : sans cela, chaque carte de la fenêtre garde ~15 tenseurs de la taille
        de chaque fenêtre de source jusqu'à la passe arrière (pic de 5,6 Go et blocage du Jetson à 8 Go partagés)."""
        if not torch.is_grad_enabled():
            return render_step(sources, keep, frame_hw, self.lut5)
        return checkpoint(render_step, sources, keep, frame_hw, self.lut5, use_reentrant=False,
                          preserve_rng_state=False)  # rendu sans tirage aléatoire

    def result(self) -> WindowLosses:
        terms = torch.cat(self.terms) if self.terms else torch.zeros(0, device=self.device)
        return WindowLosses(loss=terms.mean() if len(terms) else None, n_frames=len(terms),
                            records=tuple(self.records))


def _ratio(score: dict[str, float]) -> float:
    """Masse prédite / masse observée d'une ligne de frame_scores, NaN sans pluie observée."""
    return score["pred_mass"] / score["target_mass"] if score["target_mass"] > 0 else float("nan")


Emit = Callable[[torch.Tensor, torch.Tensor, int, int], None]  # (sources, porte, origine, horizon)


Step = Callable[..., StepOutput]


def _stepper(model: Forecaster, recompute: bool) -> Step:
    """model.step, recalculé en passe arrière à l'entraînement : sans cela, chaque pas de la fenêtre garde ses
    tenseurs par source (B, N, K, ·) jusqu'à la passe arrière (1,9 Go en phase A, 2,5 Go en phase B sur les lots
    les plus chargés, contre ~50 Mo recalculés ; le modèle n'a pas de tirage aléatoire)."""
    if not (recompute and torch.is_grad_enabled()):
        return model.step
    return lambda *args: checkpoint(model.step, *args, use_reentrant=False, preserve_rng_state=False)


def run_window(model: Forecaster, windows: Sequence[Sequence[FrameNodes]], wcfg: TrainWindowConfig,
               stats: LatentStats, device: torch.device, emit: Emit, rollout: bool, recompute: bool = True) -> None:
    """Passe un lot de fenêtres alignées (même longueur) dans le modèle et confie chaque prédiction à emit :
    (i, 1) pour chaque carte i >= burn_in − 1, puis (j, 2 … horizon) pour chaque origine j déroulée.
    recompute : pas du modèle recalculés en passe arrière (sans effet sans gradient)."""
    step = _stepper(model, recompute)
    memory = TrackMemory.empty(len(windows), model.cfg.d_model, device)
    origins = set(wcfg.origins()) if rollout else set()
    for i in range(wcfg.length - 1):
        frames = [w[i] for w in windows]
        tracks = [f.track_id for f in frames]
        batch = collate(frames, stats, device)
        links = [(f.link_child, f.link_parent, f.link_share) for f in frames]
        out = step(batch, *memory.inherit(links, batch.node_mask.shape[1]))
        memory = memory.store(tracks, out.h, out.c)
        if i < wcfg.burn_in - 1:
            continue
        emit(out.sources, out.keep, i, 1)
        if i in origins:
            _roll(step, batch, out, memory, tracks, wcfg.horizon, emit, i)


def window_losses(model: Forecaster, samples: Sequence[WindowSample], wcfg: TrainWindowConfig, stats: LatentStats,
                  lut5: torch.Tensor, device: torch.device, rollout: bool, mass_weight: float = 0.0) -> WindowLosses:
    """Pertes d'un lot de fenêtres alignées (même longueur) ; rollout : origines déroulées jusqu'à l'horizon ;
    mass_weight : poids de la pénalité de masse dans l'objectif."""
    scorer = _Scorer(samples, lut5, device, mass_weight)
    run_window(model, [s.frames for s in samples], wcfg, stats, device, scorer.add, rollout)
    return scorer.result()


def _roll(step: Step, batch, out, memory: TrackMemory, tracks: list[np.ndarray], horizon: int,
          emit: Emit, origin: int) -> None:
    """Pas 2 … horizon depuis l'origine, sur les prédictions ; la mémoire de la fenêtre n'est pas modifiée."""
    same = [identity_links(t) for t in tracks]
    keep = out.keep
    for k in range(2, horizon + 1):
        batch = with_motion(batch, out.sources, keep)
        out = step(batch, *memory.inherit(same, batch.node_mask.shape[1]))
        memory = memory.store(tracks, out.h, out.c)
        keep = keep * out.keep
        emit(out.sources, keep, origin, k)
