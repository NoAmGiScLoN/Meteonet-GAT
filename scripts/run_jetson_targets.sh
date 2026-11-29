#!/usr/bin/env bash
# Magasin des cibles radar (E9 : pixels de chaque nœud, cellules non suivies, pixels manquants) sur le Jetson.
# Calcul CPU seulement (segmentation et recadrages, pas d'encodeur).
#   (avant tout) environnement : import de pyarrow et de target_build (arrêt si une dépendance manque)
#   0. entrées   (~1 min)  : 36 mois DONE du tracker et du jeu de nœuds, fichiers npz 2016-2018, place disque
#   1. smoke     (~1 min)  : une journée (SMOKE_DAY) avec WORKERS_LIST processus ; débit, taille par carte,
#                            projection sur 2016-2018, sorties identiques entre nombres de processus. Une journée
#                            tient dans un seul fichier : un seul processus travaille
#   2. complet   (~1-2 h)  : 2016-01 à 2018-12 avec WORKERS processus, --resume (relancer reprend au dernier mois)
#   3. résumé    (~1 min)  : cellules = nœuds par mois, taille totale, pixels non suivis et manquants
#   4. références (GPU)    : persistance, advection et plancher de l'encodeur sur le split EVAL_SPLIT à 5, 15 et
#                            30 min (gat_eval) ; EVAL_MAX_WINDOWS limite le nombre de fenêtres (vide = toutes)
# Une étape qui échoue n'arrête pas les suivantes ; le bilan s'affiche à la fin.
# Entrées déjà sur le Jetson : results/09_tracking_v2 (E6), results/11_nodes (E8), DATA (npz).
# Usage (racine du dépôt, sur le Jetson) :
#   mkdir -p results/12_targets_logs && STAGES="0 1" PY=~/gatenv/bin/python nohup bash scripts/run_jetson_targets.sh > results/12_targets_logs/smoke.log 2>&1 &
#   STAGES="2 3" WORKERS=3 PY=~/gatenv/bin/python nohup bash scripts/run_jetson_targets.sh > results/12_targets_logs/full.log 2>&1 &
# Variables : PY (python3)  STAGES ("0 1")  WORKERS (3)  WORKERS_LIST ("1 2")  TRACK (results/09_tracking_v2)
#             NODES (results/11_nodes)  OUT (results/12_targets)  SMOKE_DAY (2016-06-01)  MIN_FREE_GB (8)
#             DEV (cuda)  EVAL_SPLIT (val)  EVAL_OUT (results/13_gat/baselines_<split>)  EVAL_MAX_WINDOWS (vide)
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
PY="${PY:-python3}"
STAGES="${STAGES:-0 1}"
WORKERS="${WORKERS:-3}"
WORKERS_LIST="${WORKERS_LIST:-1 2}"
TRACK="${TRACK:-results/09_tracking_v2}"
NODES="${NODES:-results/11_nodes}"
OUT="${OUT:-results/12_targets}"
SMOKE_DAY="${SMOKE_DAY:-2016-06-01}"
MIN_FREE_GB="${MIN_FREE_GB:-8}"
DEV="${DEV:-cuda}"
EVAL_SPLIT="${EVAL_SPLIT:-val}"
EVAL_OUT="${EVAL_OUT:-results/13_gat/baselines_${EVAL_SPLIT}}"
EVAL_MAX_WINDOWS="${EVAL_MAX_WINDOWS:-}"
SMOKE="${OUT}_smoke"
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
export OUT SMOKE TRACK NODES MIN_FREE_GB
STATUS=()
T0=$SECONDS

echo "commit : $(git rev-parse --short HEAD 2>/dev/null || echo inconnu) | $(date '+%F %H:%M')"

CHECK_EVAL=0
case " $STAGES " in *" 4 "*) CHECK_EVAL=1 ;; esac  # gat_eval importe torch : vérifié seulement pour l'étape 4
CHECK_EVAL="$CHECK_EVAL" "$PY" - <<'PYEOF' || { echo "Vérification de l'environnement échouée : arrêt."; exit 1; }
import importlib, os, sys
print("python", sys.version.split()[0])
# pandas ne cherche pyarrow qu'à la première lecture parquet : import explicite, puis le constructeur et ses
# dépendances, pour échouer ici plutôt que dans un processus de lecture
for name in ("pyarrow", "target_build") + (("gat_eval",) if os.environ.get("CHECK_EVAL") == "1" else ()):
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
track, nodes, out = Path(os.environ["TRACK"]), Path(os.environ["NODES"]), Path(os.environ["OUT"])
months = [f"{y}-{m:02d}" for y in (2016, 2017, 2018) for m in range(1, 13)]
ok = True
for name, root in (("tracker", track), ("nœuds", nodes)):
    missing = [m for m in months if not (root / m / "DONE").exists()]
    print(f"{name} : {36 - len(missing)}/36 mois DONE", f"(manquants : {missing[:6]})" if missing else "")
    ok &= not missing and (root / "run_config.json").is_file()
data = Path("DATA")
files = {y: len(list(data.glob(f"NW_rainfall_{y}/rainfall-NW-{y}-*/rainfall_NW_*.npz"))) for y in (2016, 2017, 2018)}
print("fichiers npz :", files)
probe = out if out.exists() else out.parent
free_gb = shutil.disk_usage(probe).free / 1e9
need = float(os.environ["MIN_FREE_GB"])
print(f"place libre : {free_gb:.1f} Go (minimum {need:.0f} Go)")
sys.exit(0 if ok and all(files.values()) and free_gb >= need else 1)
PYEOF
}

smoke() {
    local w
    for w in $WORKERS_LIST; do
        "$PY" src/target_build.py --start "${SMOKE_DAY:0:7}" --end "${SMOKE_DAY:0:7}" \
            --start-time "${SMOKE_DAY}T00:00" --end-time "${SMOKE_DAY}T23:55" --tracker-dir "$TRACK" \
            --nodes-dir "$NODES" --out "$SMOKE/w$w" --workers "$w" --overwrite \
            --smoke-report "$SMOKE/w$w.json" || return 1
    done
    "$PY" - "$WORKERS_LIST" <<'PYEOF'
import hashlib, json, os, sys
smoke = os.environ["SMOKE"]
digests = {}
for w in sys.argv[1].split():
    r = json.load(open(f"{smoke}/w{w}.json"))
    print(f"W={w} : {r['frames_per_s']:.1f} cartes/s, {r['bytes_per_frame'] / 1e3:.1f} ko/carte, "
          f"pic RSS {r['peak_rss_mb']} Mo -> projection {r['projected_hours_full']:.2f} h (un processus), "
          f"{r['projected_gb_full']:.1f} Go")
    month = sorted(d for d in os.listdir(f"{smoke}/w{w}") if d[:2] == "20")[0]
    folder = f"{smoke}/w{w}/{month}"
    digests[w] = tuple(hashlib.sha256(open(f"{folder}/{f}", "rb").read()).hexdigest()
                       for f in sorted(os.listdir(folder)) if f.endswith((".npy", ".parquet")))
same = len(set(digests.values())) == 1
print("sorties identiques entre nombres de processus :", "OUI" if same else "NON")
sys.exit(0 if same else 1)
PYEOF
}

summary() {
    "$PY" - <<'PYEOF'
import json, os
from pathlib import Path
import pandas as pd
from node_store import load_nodes
from target_store import month_dirs
out, nodes_dir = Path(os.environ["OUT"]), Path(os.environ["NODES"])
nodes = load_nodes(nodes_dir).groupby("month").size()
rows = [json.load(open(d / "month_summary.json")) for d in month_dirs(out)]
table = pd.DataFrame(rows)
table["nodes"] = table.month.map(nodes)
bad = table[table.cells != table.nodes]
size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e9
print(f"{len(table)} mois, {table.cells.sum():,} cellules ({table.nodes.sum():,} nœuds), {table.frames.sum():,} cartes,"
      f" {size:.2f} Go")
print("mois où cellules != nœuds :", list(bad.month) or "aucun")
print(table[["month", "frames", "cells", "untracked_px", "missing_xor_px", "seconds"]].to_string(index=False))
PYEOF
}

for stage in $STAGES; do
    case $stage in
        0) run "0 entrées" check_inputs ;;
        1) run "1 smoke" smoke ;;
        2) run "2 complet" "$PY" src/target_build.py --start 2016-01 --end 2018-12 --tracker-dir "$TRACK" \
               --nodes-dir "$NODES" --out "$OUT" --workers "$WORKERS" --resume \
               --smoke-report "$OUT/throughput.json" ;;
        3) run "3 résumé" summary ;;
        4) run "4 références" "$PY" src/gat_eval.py --targets "$OUT" --nodes "$NODES" --tracker "$TRACK" \
               --split "$EVAL_SPLIT" --out "$EVAL_OUT" --device "$DEV" --overwrite \
               ${EVAL_MAX_WINDOWS:+--max-windows "$EVAL_MAX_WINDOWS"} ;;
        *) echo "étape inconnue : $stage" ;;
    esac
done

echo "=== bilan ($(( (SECONDS - T0) / 60 )) min)"
printf '%s\n' ${STATUS[@]+"${STATUS[@]}"}  # forme sûre sous set -u avec un tableau vide (bash 3.2)
