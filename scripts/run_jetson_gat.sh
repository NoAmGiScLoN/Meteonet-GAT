#!/usr/bin/env bash
# Entraînement du prévisionniste GAT-LSTM (E9, D36–D38) sur le Jetson (GPU).
#   (avant tout) environnement : import de pyarrow, torch et gat_train (arrêt si une dépendance manque)
#   0. entrées   (~1 min)  : 36 mois DONE des cibles, des nœuds et du tracker, table de profils, CUDA, place disque
#   1. smoke     (~5 min)  : SMOKE_STEPS pas de phase A puis une validation sur SMOKE_VAL fenêtres ; secondes par
#                            pas, pic de mémoire GPU, pas écartés, projection d'une époque en heures
#   2. phase A   (long)    : pas appris de 5 min, entrées observées, EPOCHS_A époques (ou MAX_STEPS_A pas)
#   3. phase B   (long)    : déroulé jusqu'à 15 min depuis best.pt de la phase A, EPOCHS_B époques (ou MAX_STEPS_B)
#   4. éval val  (~2 h)    : gat_eval de best.pt de la phase B sur toutes les fenêtres val (5, 15 et 30 min,
#                            modèle et références)
#   5. résumé    (~1 min)  : meilleure validation de chaque run (score, NRMSE, masse et CSI à 5 et 15 min) et
#                            évaluations val (modèle de chaque ordre contre l'advection)
# Ordre du GAT (GAT_ORDER) : after (LSTM puis GAT), before (GAT puis LSTM), sandwich (LSTM, GAT, LSTM) ou none
# (sans GAT, ablation du §1.2) ; les étapes 1 à 4 écrivent dans RUNS/<ordre>/smoke, phase_a, phase_b et eval_val.
# POSITION=0 : position des cellules sur la carte masquée (représentation sans géographie, D40), dossier
# RUNS/<ordre>_nopos.
# Les anciens runs au premier niveau de RUNS (phase_a, phase_b, phase_b_mass…) ne sont ni repris ni écrasés : le
# résumé les liste seulement.
# Pénalité de masse : un run d'avant elle ne se reprend qu'avec MASS_WEIGHT=0 ; une phase B neuve depuis un ancien
# best.pt (--init-from) prend MASS_WEIGHT.
# Une étape qui échoue n'arrête pas les suivantes ; le bilan s'affiche à la fin. Relancer une étape reprend au
# dernier point de reprise du run (--resume) ; un dossier sans point de reprise est recréé.
# Entrées déjà sur le Jetson : results/12_targets, results/11_nodes, results/09_tracking_v2,
# results/03_variable_sources (table de profils diff7).
# Usage (racine du dépôt, sur le Jetson) :
#   mkdir -p results/13_gat_logs && STAGES="0 1" PY=~/gatenv/bin/python nohup bash scripts/run_jetson_gat.sh > results/13_gat_logs/smoke.log 2>&1 &
#   GAT_ORDER=sandwich STAGES="2 3 4" PY=~/gatenv/bin/python nohup bash scripts/run_jetson_gat.sh > results/13_gat_logs/sandwich.log 2>&1 &
# Variables : PY (python3)  STAGES ("0 1")  DEV (cuda)  BATCH (4)  TARGETS (results/12_targets)
#             NODES (results/11_nodes)  TRACK (results/09_tracking_v2)  RUNS (results/13_gat)  SMOKE_STEPS (20)
#             SMOKE_VAL (8)  EPOCHS_A (1)  EPOCHS_B (1)  MAX_STEPS_A / MAX_STEPS_B (vides)  VAL_EVERY (500)
#             VAL_WINDOWS (64)  MIN_FREE_GB (5)  MASS_WEIGHT (1.0 : poids de la pénalité de masse, 0 = sans)
#             GAT_ORDER (after)  POSITION (1 : avec la position, 0 : sans)
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
PY="${PY:-python3}"
STAGES="${STAGES:-0 1}"
DEV="${DEV:-cuda}"
BATCH="${BATCH:-4}"
TARGETS="${TARGETS:-results/12_targets}"
NODES="${NODES:-results/11_nodes}"
TRACK="${TRACK:-results/09_tracking_v2}"
RUNS="${RUNS:-results/13_gat}"
SMOKE_STEPS="${SMOKE_STEPS:-20}"
SMOKE_VAL="${SMOKE_VAL:-8}"
EPOCHS_A="${EPOCHS_A:-1}"
EPOCHS_B="${EPOCHS_B:-1}"
MAX_STEPS_A="${MAX_STEPS_A:-}"
MAX_STEPS_B="${MAX_STEPS_B:-}"
VAL_EVERY="${VAL_EVERY:-500}"
VAL_WINDOWS="${VAL_WINDOWS:-64}"
MIN_FREE_GB="${MIN_FREE_GB:-5}"
MASS_WEIGHT="${MASS_WEIGHT:-1.0}"
GAT_ORDER="${GAT_ORDER:-after}"
case $GAT_ORDER in
    after|before|none|sandwich) ;;
    *) echo "GAT_ORDER inconnu : $GAT_ORDER (after, before, none ou sandwich) : arrêt."; exit 1 ;;
esac
POSITION="${POSITION:-1}"
case $POSITION in
    1) SUFFIX=""; POSITION_FLAG=() ;;
    0) SUFFIX="_nopos"; POSITION_FLAG=(--no-position) ;;
    *) echo "POSITION inconnu : $POSITION (1 ou 0) : arrêt."; exit 1 ;;
esac
ORDER_DIR="$RUNS/$GAT_ORDER$SUFFIX"
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
export TARGETS NODES TRACK RUNS MIN_FREE_GB BATCH DEV
STATUS=()
T0=$SECONDS

echo "commit : $(git rev-parse --short HEAD 2>/dev/null || echo inconnu) | $(date '+%F %H:%M')"

"$PY" - <<'PYEOF' || { echo "Vérification de l'environnement échouée : arrêt."; exit 1; }
import importlib, sys
print("python", sys.version.split()[0])
for name in ("pyarrow", "torch", "gat_train"):
    try:
        importlib.import_module(name)
    except ImportError as e:
        sys.exit(f"dépendance manquante ({name}) : {e} -> ~/gatenv/bin/pip install <paquet>")
print("dépendances : OK")
PYEOF

run() {  # run <nom> <commande...> : exécute, chronomètre et note le statut
    local name=$1 t=$SECONDS code
    shift
    echo "=== $name : $*"
    "$@"
    code=$?
    STATUS+=("$name : $([ $code -eq 0 ] && echo OK || echo "ÉCHEC ($code)") en $(( (SECONDS - t) / 60 )) min")
    return $code
}

check_inputs() {
    "$PY" - <<'PYEOF'
import os, shutil, sys
from pathlib import Path
import torch
months = [f"{y}-{m:02d}" for y in (2016, 2017, 2018) for m in range(1, 13)]
ok = True
for name, key in (("cibles", "TARGETS"), ("nœuds", "NODES"), ("tracker", "TRACK")):
    root = Path(os.environ[key])
    missing = [m for m in months if not (root / m / "DONE").exists()]
    print(f"{name} : {36 - len(missing)}/36 mois DONE", f"(manquants : {missing[:6]})" if missing else "")
    ok &= not missing
luts = list(Path("results/03_variable_sources").glob("*.pt"))
print("tables de profils :", len(luts))
cuda = torch.cuda.is_available() or not os.environ["DEV"].startswith("cuda")
print("CUDA :", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "indisponible")
runs = Path(os.environ["RUNS"])
free_gb = shutil.disk_usage(runs if runs.exists() else runs.parent).free / 1e9
print(f"place libre : {free_gb:.1f} Go (minimum {float(os.environ['MIN_FREE_GB']):.0f} Go)")
sys.exit(0 if ok and luts and cuda and free_gb >= float(os.environ["MIN_FREE_GB"]) else 1)
PYEOF
}

mode_for() {  # mode_for <dossier> : --resume s'il existe un point de reprise, sinon --overwrite (rien à perdre)
    if [ -f "$1/last.pt" ] || [ -f "$1/prev.pt" ]; then echo "--resume"; else echo "--overwrite"; fi
}

train() {  # train <dossier> <époques> <pas max> <options...>
    local out=$1 epochs=$2 steps=$3
    shift 3
    "$PY" src/gat_train.py --targets "$TARGETS" --nodes "$NODES" --tracker "$TRACK" --out "$out" \
        --device "$DEV" --batch "$BATCH" --epochs "$epochs" --val-every "$VAL_EVERY" --val-windows "$VAL_WINDOWS" \
        --mass-weight "$MASS_WEIGHT" ${steps:+--max-steps "$steps"} "$(mode_for "$out")" "$@"
}

phase_b() {  # phase_b <dossier A> <dossier B> <options...> : déroulé depuis le meilleur modèle de la phase A
    local a=$1 b=$2
    shift 2
    [ -f "$a/best.pt" ] || { echo "phase B : $a/best.pt absent (lancer la phase A d'abord)"; return 1; }
    train "$b" "$EPOCHS_B" "$MAX_STEPS_B" --rollout --init-from "$a/best.pt" "$@"
}

eval_val() {  # gat_eval de la phase B de l'ordre choisi sur toutes les fenêtres val
    local ck="$ORDER_DIR/phase_b/best.pt"
    [ -f "$ck" ] || { echo "éval : $ck absent (lancer la phase B d'abord)"; return 1; }
    "$PY" src/gat_eval.py --targets "$TARGETS" --nodes "$NODES" --tracker "$TRACK" --split val --device "$DEV" \
        --checkpoint "$ck" --out "$ORDER_DIR/eval_val" --overwrite
}

smoke() {
    "$PY" src/gat_train.py --targets "$TARGETS" --nodes "$NODES" --tracker "$TRACK" --out "$ORDER_DIR/smoke" \
        --device "$DEV" --batch "$BATCH" --max-steps "$SMOKE_STEPS" --val-every "$SMOKE_STEPS" \
        --val-windows "$SMOKE_VAL" --ckpt-every "$SMOKE_STEPS" --mass-weight "$MASS_WEIGHT" \
        --gat-order "$GAT_ORDER" ${POSITION_FLAG[@]+"${POSITION_FLAG[@]}"} --overwrite || return 1
    SMOKE_DIR="$ORDER_DIR/smoke" "$PY" - <<'PYEOF'
import os
from pathlib import Path
import pandas as pd
from data_split import SplitConfig, benchmark_days, default_benchmark_paths, excluded_days
from gat_data import TrainWindowConfig, train_windows
batch = int(os.environ["BATCH"])
smoke_dir = Path(os.environ["SMOKE_DIR"])
log = pd.read_csv(smoke_dir / "train.csv")
steady = log.iloc[3:] if len(log) > 5 else log  # les premiers pas chargent les mois
sec = steady.seconds.median()
excluded = excluded_days(benchmark_days(default_benchmark_paths(Path("."))), SplitConfig())
n_windows = len(train_windows(Path(os.environ["TARGETS"]), "train", TrainWindowConfig(), excluded))
steps = -(-n_windows // batch)
skipped = log.skipped.notna().sum()  # colonne vide (NaN) sauf sur les pas écartés
print(f"{len(log)} pas : {sec:.2f} s/pas (médiane), pic mémoire GPU {log.peak_mem_mb.max()} Mo, {skipped} pas "
      f"écartés, perte {log.loss.iloc[0]:.3f} -> {log.loss.iloc[-1]:.3f}")
print(f"dont attente des données {steady.wait_s.median():.2f} s, avant {steady.forward_s.median():.2f} s, "
      f"arrière {steady.backward_s.median():.2f} s (médianes)")
print(f"mémoire max : réservée par CUDA {log.reserved_mb.max()} Mo, processus {log.rss_mb.max()} Mo "
      "(RAM totale ~7 500 Mo partagée CPU/GPU)")
print(f"{n_windows} fenêtres d'entraînement, {steps} pas par époque (lot {batch}) -> {steps * sec / 3600:.1f} h "
      "par époque en phase A (la phase B rend ~1,5 fois plus de cartes)")
print(pd.read_csv(smoke_dir / "val.csv").to_string(index=False))
PYEOF
}

summary() {
    "$PY" - <<'PYEOF'
import os
from pathlib import Path
import pandas as pd
runs = Path(os.environ["RUNS"])
rows = []
for path in sorted(runs.glob("**/val.csv")):
    val = pd.read_csv(path)
    key = "score_k3" if "score_k3" in val else "nrmse_k3"  # runs d'avant la pénalité de masse : NRMSE seule
    if path.parent.name == "smoke" or key not in val or val[key].isna().all():
        continue
    rows.append({"run": str(path.parent.relative_to(runs)), **val.loc[val[key].idxmin()].to_dict(),
                 "validations": len(val)})
print(pd.DataFrame(rows).to_string(index=False) if rows else "aucune validation")
cols = ["method", "horizon", "nrmse_median", "csi_1_mean", "csi_10_mean", "mass_ratio_median"]
evals, refs = [], None
for path in sorted(runs.glob("*/eval_val/summary.csv")):
    s = pd.read_csv(path).assign(order=path.parent.parent.name)
    evals.append(s[s.method == "model"])
    if refs is None and (s.method == "advection").any():
        refs = s[s.method.isin(["advection", "ideal_advection"])]
if evals:
    print("évaluations val (toutes les fenêtres ; références : colonne order = évaluation d'où elles viennent) :")
    print(pd.concat(evals + ([refs] if refs is not None else [])).reindex(columns=cols + ["order"])
          .to_string(index=False))
base = runs / "baselines_val" / "summary.csv"
if base.exists():
    b = pd.read_csv(base)
    print("références (toutes les fenêtres val, 12 origines par fenêtre) :")
    print(b[b.horizon.isin([1, 3])][["method", "horizon", "nrmse_median", "csi_1_mean", "csi_10_mean"]]
          .to_string(index=False))
PYEOF
}

for stage in $STAGES; do
    case $stage in
        0) run "0 entrées" check_inputs ;;
        1) run "1 smoke" smoke ;;
        2) run "2 phase A ($GAT_ORDER$SUFFIX)" train "$ORDER_DIR/phase_a" "$EPOCHS_A" "$MAX_STEPS_A" \
               --gat-order "$GAT_ORDER" ${POSITION_FLAG[@]+"${POSITION_FLAG[@]}"} ;;
        3) run "3 phase B ($GAT_ORDER$SUFFIX)" phase_b "$ORDER_DIR/phase_a" "$ORDER_DIR/phase_b" \
               --gat-order "$GAT_ORDER" ${POSITION_FLAG[@]+"${POSITION_FLAG[@]}"} ;;
        4) run "4 éval val ($GAT_ORDER$SUFFIX)" eval_val ;;
        5) run "5 résumé" summary ;;
        *) echo "étape inconnue : $stage" ;;
    esac
done

echo "=== bilan ($(( (SECONDS - T0) / 60 )) min)"
printf '%s\n' ${STATUS[@]+"${STATUS[@]}"}  # forme sûre sous set -u avec un tableau vide (bash 3.2)
