"""Entraînement du prévisionniste GAT-LSTM (E9) contre le radar à travers le rendu (D36–D38).

Phase A : pas appris de 5 min, entrées observées (--rollout absent). Phase B : en plus, chaque origine est
déroulée sur ses propres prédictions jusqu'à --horizon pas, en partant des poids de la phase A (--init-from).
Fenêtres du split d'entraînement (blocs de 3 jours E7, sans trou), tirées dans un ordre aléatoire par époque ;
validation sur un tirage fixe de fenêtres du split de validation, déroulé compris ; best.pt suit la NRMSE médiane
par carte à l'horizon (15 min par défaut) de √(NRMSE² + --mass-weight × pénalité de masse), pour qu'effacer la
pluie ne soit pas récompensé ; val.csv donne aussi le rapport de masse et les CSI. Reprise exacte (--resume) :
poids, optimiseur, planning, générateurs, position dans l'époque. Sorties dans --out : run_config.json,
latent_stats.npz, last.pt / prev.pt / best.pt, train.csv, val.csv.

  PYTHONPATH=src python src/gat_train.py --targets results/12_targets --nodes results/11_nodes \\
      --tracker results/09_tracking_v2 --out results/13_gat/phase_a --device cuda
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import logging
import math
import shutil
import time
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data_split import SplitConfig, benchmark_days, default_benchmark_paths, excluded_days, split_of
from encoder_ckpt import (append_row, best_recorded, check_run_config, ensure_columns, has_checkpoint, load_checkpoint,
                          rng_state, save_best, save_checkpoint, set_rng_state, trim_csv)
from gat_batch import LatentStats
from gat_data import TrainWindowConfig, WindowSample, latent_stats, load_sample, train_windows
from gat_eval import load_lut
from gat_model import GAT_ORDERS, Forecaster, ModelConfig
from gat_steps import Guard, StepSettings, train_step, validate
from optim_schedule import ETA_MIN_FRAC, positive_float
from prefetch import prefetch
from proc_mem import reserved_mb, rss_mb
from target_frames import TargetSource
from train_guard import SkipCounter, Snapshot
from window_data import NodeSource

logger = logging.getLogger("gat_train")
ROOT = Path(__file__).resolve().parent.parent
STATS_FILE = "latent_stats.npz"
MUTABLE = {"max_steps", "epochs", "val_every", "ckpt_every", "device", "prefetch", "resume", "overwrite"}
SPIKE_WINDOW = 50
DEFAULT_MASS_WEIGHT = 1.0  # à 15 min, la phase B gardait 0,62 de la masse : log²(0,62) ≈ 0,23 pour NRMSE² ≈ 0,4


@dataclasses.dataclass(frozen=True)
class Run:
    """Tout ce que la boucle lit : arguments, fenêtres, statistiques, modèle et sources de données."""
    args: argparse.Namespace
    wcfg: TrainWindowConfig
    stats: LatentStats
    dims: np.ndarray
    model_cfg: ModelConfig
    train: pd.DataFrame
    val: pd.DataFrame
    device: torch.device


def _non_negative(text: str) -> float:
    value = float(text)
    if not (math.isfinite(value) and value >= 0):
        raise argparse.ArgumentTypeError(f"doit être fini et >= 0 : {text}")
    return value


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("--targets", "--nodes", "--tracker", "--out"):
        p.add_argument(name, type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--lut-dir", type=Path, default=ROOT / "results" / "03_variable_sources")
    p.add_argument("--train-split", default="train")
    p.add_argument("--val-split", default="val")
    p.add_argument("--no-exclusion", action="store_true", help="n'exclut pas les jours du benchmark E5 (tests)")
    w, m = TrainWindowConfig(), ModelConfig()
    for name, default in (("--length", w.length), ("--burn-in", w.burn_in), ("--horizon", w.horizon),
                          ("--origin-stride", w.origin_stride), ("--d-model", m.d_model),
                          ("--src-hidden", m.src_hidden), ("--heads", m.heads), ("--gat-layers", m.gat_layers),
                          ("--batch", 4), ("--epochs", 1), ("--val-every", 500), ("--val-windows", 64),
                          ("--ckpt-every", 100), ("--prefetch", 2), ("--seed", 0)):
        p.add_argument(name, type=int, default=default)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--radius-px", type=positive_float, default=m.radius_px)
    p.add_argument("--gat-order", choices=GAT_ORDERS, default=m.gat_order)
    p.add_argument("--no-position", action="store_true",
                   help="masque la position des cellules sur la carte (représentation sans géographie, D40)")
    p.add_argument("--lr", type=positive_float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--clip", type=positive_float, default=1.0)
    p.add_argument("--spike-factor", type=positive_float, default=10.0)
    p.add_argument("--mass-weight", type=_non_negative, default=DEFAULT_MASS_WEIGHT,
                   help="poids de la pénalité de masse (log² du rapport des masses) dans l'objectif")
    p.add_argument("--rollout", action="store_true", help="phase B : déroulé jusqu'à --horizon pas")
    p.add_argument("--init-from", type=Path, default=None, help="poids seuls d'un best.pt / last.pt (run neuf)")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--overwrite", action="store_true")
    return p


def _prepare_out(a: argparse.Namespace) -> None:
    if a.out.exists() and any(a.out.iterdir()):
        if a.overwrite:
            shutil.rmtree(a.out)
        elif not a.resume:
            raise FileExistsError(f"{a.out} n'est pas vide : --resume ou --overwrite")
    if a.resume and not has_checkpoint(a.out):
        raise FileNotFoundError(f"--resume : aucun point de reprise dans {a.out}")
    a.out.mkdir(parents=True, exist_ok=True)


def _latent(a: argparse.Namespace, excluded: frozenset) -> tuple[np.ndarray, LatentStats]:
    """Statistiques du latent sur les jours d'entraînement, calculées une fois et gardées dans --out."""
    path = a.out / STATS_FILE
    if path.exists():
        z = np.load(path)
        return z["dims"], LatentStats(mean=z["mean"], std=z["std"])
    cfg = SplitConfig()
    dims, stats = latent_stats(a.nodes, keep_day=lambda d: split_of(d, cfg, excluded) == a.train_split)
    tmp = a.out / f".{STATS_FILE}.tmp.npz"
    np.savez(tmp, dims=dims, mean=stats.mean, std=stats.std)
    tmp.replace(path)
    return dims, stats


# Options ajoutées après coup : valeur implicite d'un run plus ancien (sans la clé) et option à donner pour le reprendre.
LEGACY_OPTIONS = {"mass_weight": (0.0, "--mass-weight 0"), "no_position": (False, "sans --no-position")}


def _check_legacy_options(a: argparse.Namespace) -> None:
    """Un run d'avant une option (clé absente de run_config.json) a tourné avec sa valeur implicite : il ne se reprend
    qu'avec elle (sinon ValueError qui nomme l'option à donner), et la clé est alors ajoutée à run_config.json."""
    path = a.out / "run_config.json"
    if not (a.resume and path.exists()):
        return
    previous = json.loads(path.read_text())
    missing = {k: v for k, v in LEGACY_OPTIONS.items() if k not in previous}
    wrong = [(key, fix) for key, (implicit, fix) in missing.items() if getattr(a, key) != implicit]
    if wrong:
        names, fixes = (", ".join(x) for x in zip(*wrong))
        raise ValueError(f"{a.out} : run d'avant les options {names} ; reprendre {fixes}, ou --overwrite")
    if missing:
        tmp = path.with_name(f".{path.name}.tmp")
        tmp.write_text(json.dumps({**previous, **{k: v[0] for k, v in missing.items()}}, indent=2))
        tmp.replace(path)


def _setup(a: argparse.Namespace) -> Run:
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("--device cuda demandé mais CUDA est indisponible")
    _prepare_out(a)
    wcfg = TrainWindowConfig(length=a.length, burn_in=a.burn_in, horizon=a.horizon, origin_stride=a.origin_stride)
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}
    _check_legacy_options(a)
    check_run_config(a.out, config, a.resume, MUTABLE)
    excluded = frozenset() if a.no_exclusion else excluded_days(
        benchmark_days(default_benchmark_paths(ROOT)), SplitConfig())
    dims, stats = _latent(a, excluded)
    model_cfg = ModelConfig(latent_dim=len(dims), d_model=a.d_model, src_hidden=a.src_hidden, heads=a.heads,
                            gat_layers=a.gat_layers, radius_px=a.radius_px, gat_order=a.gat_order,
                            use_position=not a.no_position)
    train = train_windows(a.targets, a.train_split, wcfg, excluded)
    val = train_windows(a.targets, a.val_split, wcfg, excluded)
    if train.empty or val.empty:
        raise ValueError(f"fenêtres absentes : {len(train)} ({a.train_split}), {len(val)} ({a.val_split})")
    if len(val) > a.val_windows:
        val = val.sample(n=a.val_windows, random_state=a.seed).sort_values("start", ignore_index=True)
    return Run(args=a, wcfg=wcfg, stats=stats, dims=dims, model_cfg=model_cfg, train=train, val=val,
               device=torch.device(a.device))


def _batches(run: Run, starts: Sequence[pd.Timestamp]) -> Iterator[list[WindowSample]]:
    """Lots de fenêtres chargés dans l'ordre (sources de données propres à cet itérateur : un fil chacun)."""
    nodes = NodeSource(run.args.nodes, run.args.tracker, run.dims)
    targets = TargetSource(run.args.targets)
    b = run.args.batch
    for i in range(0, len(starts), b):
        yield [load_sample(nodes, targets, s, run.wcfg) for s in starts[i:i + b]]


def _payload(run: Run, model, opt, sched, step: int, epoch: int, pos: int, best: float, guard: Guard) -> dict:
    return {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "rng": rng_state(),
            "step": step, "epoch": epoch, "pos": pos, "best_val": best, "n_skipped": guard.skips.total,
            "norms": list(guard.norms),
            "model_cfg": dataclasses.asdict(run.model_cfg), "latent_dims": run.dims,
            "latent_mean": run.stats.mean, "latent_std": run.stats.std, "window": dataclasses.asdict(run.wcfg)}


def _validate(run: Run, model, lut5, step: int, best: float) -> float:
    row = validate(model, _batches(run, list(run.val.start)), run.wcfg, run.stats, lut5, run.device,
                   run.args.mass_weight)
    append_row(run.args.out / "val.csv", {"step": step, **row}, ["step", *row])
    score = row[f"score_k{run.wcfg.horizon}"]
    logger.info("validation pas %d : %s", step, row)
    if not (math.isfinite(score) and score < best):
        return best
    save_best(run.args.out, {"model": model.state_dict(), "step": step, "best_val": score,
                             "model_cfg": dataclasses.asdict(run.model_cfg), "latent_dims": run.dims,
                             "latent_mean": run.stats.mean, "latent_std": run.stats.std})
    return score


def cosine_factor(step: int, total: int) -> float:
    """Facteur du taux après `step` pas sur `total` : cosinus de 1 à ETA_MIN_FRAC, puis ETA_MIN_FRAC. Sans état
    propre au planning : allonger --max-steps à la reprise allonge la courbe."""
    progress = min(step, total) / max(total, 1)
    return ETA_MIN_FRAC + (1 - ETA_MIN_FRAC) * 0.5 * (1 + math.cos(math.pi * progress))


def _check_init(path: Path, run: Run) -> dict:
    """Poids d'un run précédent, refusés si son ordre du GAT ou son usage de la position diffère, ou si son latent
    n'était pas normalisé de la même façon."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if "model" not in ck:
        raise ValueError(f"{path} : pas de poids de modèle (clé 'model')")
    saved = ck.get("model_cfg", {})
    order = saved.get("gat_order", run.model_cfg.gat_order)
    if order != run.model_cfg.gat_order:
        raise ValueError(f"{path} : poids d'un modèle d'ordre {order!r}, ce run est d'ordre "
                         f"{run.model_cfg.gat_order!r} (--gat-order)")
    position = saved.get("use_position", True)
    if position != run.model_cfg.use_position:
        raise ValueError(f"{path} : poids d'un modèle {'avec' if position else 'sans'} la position, ce run est "
                         f"{'avec' if run.model_cfg.use_position else 'sans'} (--no-position)")
    if "latent_dims" in ck:
        same = (np.array_equal(ck["latent_dims"], run.dims) and np.allclose(ck["latent_mean"], run.stats.mean)
                and np.allclose(ck["latent_std"], run.stats.std))
        if not same:
            raise ValueError(f"{path} : statistiques du latent différentes de celles de ce run")
    return ck["model"]


def _peak_mem_mb(device: torch.device) -> int:
    """Pic de mémoire CUDA allouée depuis le début du run (0 hors CUDA)."""
    return int(torch.cuda.max_memory_allocated(device) / 2 ** 20) if device.type == "cuda" else 0


def train(run: Run) -> int:
    a = run.args
    torch.manual_seed(a.seed)
    model = Forecaster(run.model_cfg).to(run.device)
    if a.init_from is not None and not a.resume:
        model.load_state_dict(_check_init(a.init_from, run))
    per_epoch = math.ceil(len(run.train) / a.batch)
    total = a.max_steps if a.max_steps is not None else a.epochs * per_epoch
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: cosine_factor(s, total))
    guard = Guard(norms=collections.deque(maxlen=SPIKE_WINDOW), skips=SkipCounter(), snapshot=Snapshot())
    step, epoch, pos, best = 0, 0, 0, best_recorded(a.out)
    h = run.wcfg.horizon
    columns = list(dict.fromkeys(["step", "epoch", "lr", "loss", "n_frames", "nrmse_k1", f"nrmse_k{h}",
                                  "mass_k1", f"mass_k{h}", "grad_norm", "skipped", "seconds", "wait_s",
                                  "forward_s", "backward_s", "peak_mem_mb", "reserved_mb", "rss_mb"]))
    if a.resume:
        ck = load_checkpoint(a.out)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        for group, base in zip(opt.param_groups, sched.base_lrs):  # taux du pas suivant selon le total courant
            group["lr"] = base * cosine_factor(sched.last_epoch, total)
        set_rng_state(ck["rng"])
        step, epoch, pos, best = ck["step"], ck["epoch"], ck["pos"], min(ck["best_val"], best)
        guard.skips = SkipCounter(total=ck.get("n_skipped", 0))
        guard.norms.extend(ck.get("norms", []))
        for name in ("train.csv", "val.csv"):
            trim_csv(a.out / name, step)
        ensure_columns(a.out / "train.csv", columns)  # journal d'une version précédente : une seule largeur
    lut5 = load_lut(a.lut_dir, run.device)
    settings = StepSettings(clip=a.clip, spike_factor=a.spike_factor, rollout=a.rollout, mass_weight=a.mass_weight)
    logger.info("%d fenêtres d'entraînement, %d de validation ; %d pas (%d par époque)", len(run.train),
                len(run.val), total, per_epoch)
    while step < total:
        order = np.random.default_rng(a.seed + epoch).permutation(len(run.train))
        starts = list(run.train.start.iloc[order[pos * a.batch:]])
        t0 = time.perf_counter()
        for samples in prefetch(_batches(run, starts), depth=a.prefetch):
            wait = time.perf_counter() - t0  # attente du lot (chargement non recouvert par le calcul)
            step, pos = step + 1, pos + 1
            lr = opt.param_groups[0]["lr"]
            row = train_step(model, opt, samples, run.wcfg, run.stats, lut5, run.device, settings, guard, step)
            sched.step()
            append_row(a.out / "train.csv", {"step": step, "epoch": epoch, "lr": lr, **row,
                                             "seconds": round(time.perf_counter() - t0, 3),
                                             "wait_s": round(wait, 3),
                                             "peak_mem_mb": _peak_mem_mb(run.device),
                                             "reserved_mb": reserved_mb(run.device), "rss_mb": rss_mb()}, columns)
            t0 = time.perf_counter()
            if step % a.val_every == 0 or step == total:
                best = _validate(run, model, lut5, step, best)
            if step % a.ckpt_every == 0 or step == total:
                save_checkpoint(a.out, _payload(run, model, opt, sched, step, epoch, pos, best, guard))
            if step >= total:
                break
        else:
            epoch, pos = epoch + 1, 0
    logger.info("terminé : pas %d, %d écartés, meilleur score val %.4f", step, guard.skips.total, best)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Point d'entrée CLI ; retourne 0 en cas de succès."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    return train(_setup(build_parser().parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
