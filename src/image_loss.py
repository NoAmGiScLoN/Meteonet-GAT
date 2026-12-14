"""Rendu de cartes entières à partir des sources diff7 et perte en espace image du prévisionniste (E9).

Les sources sont en pixels de la carte (X colonne, Y ligne), donc le moteur de rendu de l'ajustement
(variable_source_fit.render_windowed, profil de diffusion) rend directement la carte complète. La perte par carte
est la NRMSE² sur la racine du taux (même forme que l'ajustement, avec EPS pour un gradient fini en zéro) sur les
pixels pris en compte ; une carte sans pluie observée prise en compte n'a pas de perte définie (NaN, à écarter).
La pénalité de masse (log du rapport des masses prédite et observée, au carré) empêche le modèle de gagner en NRMSE
en effaçant la pluie quand il ne sait pas où elle ira.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from variable_source_fit import EPS, render_windowed

KIND = "diffusion"
N_COLS = 8
MASS_EPS = 10.0  # mm/h × pixels (quelques pixels de pluie faible) : borne le log des cartes presque sèches


def pack_sources(per_frame: Sequence[np.ndarray], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Sources (S_b, 8) de chaque carte -> params (B, S_max, 8), porte (B, S_max) à 1 sur les places réelles."""
    s_max = max([len(s) for s in per_frame] + [1])
    params = torch.zeros(len(per_frame), s_max, N_COLS, device=device)
    active = torch.zeros(len(per_frame), s_max, device=device)
    for b, src in enumerate(per_frame):
        if len(src):
            params[b, :len(src)] = torch.as_tensor(np.asarray(src, dtype=np.float32), device=device)
            active[b, :len(src)] = 1.0
    return params, active


def render_frames(params: torch.Tensor, active: torch.Tensor, frame_hw: tuple[int, int],
                  lut5: torch.Tensor) -> torch.Tensor:
    """Champ de taux (B, H, W) en mm/h ; les places à porte 0 ne sont pas évaluées."""
    return render_windowed(params, active, int(frame_hw[0]), int(frame_hw[1]), KIND, lut5)


def frame_loss(rec: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """NRMSE² par carte (B,) sur les pixels valides : Σ(√(r̂+ε) − √(r+ε))² / Σ r ; NaN si Σ r = 0."""
    v = valid.to(rec.dtype)
    err = ((rec.clamp(min=0) + EPS).sqrt() - (target + EPS).sqrt()) ** 2
    num = (err * v).sum((-2, -1))
    den = (target * v).sum((-2, -1))
    return torch.where(den > 0, num / den.clamp(min=1e-12), torch.full_like(num, float("nan")))


def mass_penalty(rec: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Pénalité de masse par carte (B,) sur les pixels valides : log²((Σ r̂ + m) / (Σ r + m)), m = MASS_EPS ;
    NaN si Σ r = 0 (comme frame_loss). Symétrique : trop de pluie coûte autant que trop peu, en rapport."""
    zero = rec.new_zeros(())
    pred = torch.where(valid, rec.clamp(min=0), zero).sum((-2, -1))  # where ne garde que le masque booléen
    obs = torch.where(valid, target, zero).sum((-2, -1))
    penalty = torch.log((pred + MASS_EPS) / (obs + MASS_EPS)) ** 2
    return torch.where(obs > 0, penalty, torch.full_like(penalty, float("nan")))


def frame_scores(rec: torch.Tensor, target: torch.Tensor, valid: torch.Tensor,
                 thresholds: Sequence[float] = (1.0, 10.0)) -> list[dict[str, float]]:
    """Par carte, sur les pixels valides : nrmse (définition de variable_source_fit.metrics ; NaN sans pluie observée),
    CSI aux seuils (mm/h), pixels de pluie observée, masses prédite et observée (mm/h × pixels). Calcul vectorisé sur
    l'appareil, une seule copie vers le CPU."""
    with torch.no_grad():
        m = valid.to(rec.dtype)
        h, t = rec.clamp(min=0) * m, target * m
        cols = [((h.sqrt() - t.sqrt()) ** 2).sum((-2, -1)), t.sum((-2, -1)), h.sum((-2, -1)),
                ((t > 0) & valid).sum((-2, -1)).to(rec.dtype)]
        for thr in thresholds:
            ph, pt = (h >= thr) & valid, (t >= thr) & valid
            cols += [(ph & pt).sum((-2, -1)).to(rec.dtype), (ph | pt).sum((-2, -1)).to(rec.dtype)]
        table = torch.stack(cols, 1).double().cpu().numpy()
    out = []
    for err2, t_mass, h_mass, rain, *csi in table:
        row = {"nrmse": float(np.sqrt(err2 / t_mass)) if t_mass > 0 else float("nan"), "rain_px": int(rain),
               "target_mass": float(t_mass), "pred_mass": float(h_mass)}
        for thr, hit, union in zip(thresholds, csi[0::2], csi[1::2]):
            row[f"csi_{thr:g}"] = float(hit / union) if union > 0 else float("nan")
        out.append(row)
    return out


def cell_scores(rec: np.ndarray, target: np.ndarray, valid: np.ndarray,
                windows: Sequence[tuple[int, int, np.ndarray]]) -> list[float]:
    """NRMSE de chaque cellule cible dans sa fenêtre (tableaux (H, W) numpy) : cible = pixels de la cellule, 0
    ailleurs ; les pixels d'autres cellules (cible > 0 hors masque) et les pixels non valides sont écartés."""
    out = []
    for y0, x0, mask in windows:
        h, w = mask.shape
        t_w = target[y0:y0 + h, x0:x0 + w]
        keep = valid[y0:y0 + h, x0:x0 + w] & (mask | (t_w == 0))
        t = np.where(mask, t_w, 0.0)[keep]
        p = np.clip(rec[y0:y0 + h, x0:x0 + w], 0, None)[keep]
        norm = np.sqrt(t.sum())
        out.append(float(np.linalg.norm(np.sqrt(p) - np.sqrt(t)) / norm) if norm > 0 else float("nan"))
    return out
