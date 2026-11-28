#!/usr/bin/env bash
# Jeu de nœuds (encodeur E7 figé sur toutes les cellules suivies par le tracker v2) sur un Jetson Orin Nano.
#   (avant tout) environnement : CUDA, puis import de pyarrow et de node_build (arrêt si une dépendance manque)
#   0. entrées   (~1 min)  : point de reprise, 36 mois DONE du tracker, fichiers npz 2016-2018
#   1. smoke     (~1 min)  : une journée (SMOKE_DAY, début de fichier) avec WORKERS_LIST processus de lecture ;
#                            débit, attente du GPU, mémoire, projection sur 2016-2018, sorties identiques entre
#                            nombres de processus (contrôle de déterminisme). Une journée tient dans un seul
#                            fichier : un seul processus travaille, le débit mesuré est celui d'un processus
#   2. complet   (~2.6 h avec 3 processus) : 2016-01 à 2018-12, --resume (relancer reprend au dernier mois DONE)
#   3. résumé    (~1 min)  : nœuds = cellules suivies du tracker, distribution de K, débit par mois
# Une étape qui échoue n'arrête pas les suivantes ; le bilan s'affiche à la fin.
# Entrées copiées depuis le Mac (<user>, <jetson-host>, <repo> à remplacer ; un dossier par commande rsync) :
#   rsync -a --partial results/09_tracking_v2/ <user>@<jetson-host>:<repo>/results/09_tracking_v2/
# Usage (racine du dépôt, sur le Jetson) :
#   mkdir -p results/11_nodes_logs && STAGES="0 1" PY=~/gatenv/bin/python nohup bash scripts/run_jetson_nodes.sh > results/11_nodes_logs/smoke.log 2>&1 &
#   STAGES="2 3" WORKERS=3 PY=~/gatenv/bin/python nohup bash scripts/run_jetson_nodes.sh > results/11_nodes_logs/full.log 2>&1 &
# Variables : PY (python3)  DEV (cuda)  REQUIRE_CUDA (1)  STAGES ("0 1")  WORKERS (3)  WORKERS_LIST ("2 3 4")
#             CKPT (results/10_e7/train_v3/best.pt)  TRACK (results/09_tracking_v2)  OUT (results/11_nodes)
#             SMOKE_DAY (2016-06-01)  THRESHOLD (0.5)  BATCH_PX (400000)
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
PY="${PY:-python3}"
DEV="${DEV:-cuda}"
REQUIRE_CUDA="${REQUIRE_CUDA:-1}"
STAGES="${STAGES:-0 1}"
WORKERS="${WORKERS:-3}"
WORKERS_LIST="${WORKERS_LIST:-2 3 4}"
CKPT="${CKPT:-results/10_e7/train_v3/best.pt}"
TRACK="${TRACK:-results/09_tracking_v2}"
OUT="${OUT:-results/11_nodes}"
SMOKE_DAY="${SMOKE_DAY:-2016-06-01}"
THRESHOLD="${THRESHOLD:-0.5}"
BATCH_PX="${BATCH_PX:-400000}"
SMOKE="${OUT}_smoke"
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
export OUT SMOKE TRACK
STATUS=()
T0=$SECONDS

echo "commit : $(git rev-parse --short HEAD 2>/dev/null || echo inconnu) | $(date '+%F %H:%M')"

REQUIRE_CUDA="$REQUIRE_CUDA" "$PY" - <<'PYEOF' || { echo "Vérification de l'environnement échouée : arrêt."; exit 1; }
import importlib, os, sys, torch
cuda = torch.cuda.is_available()
print("python", sys.version.split()[0], "| torch", torch.__version__, "| CUDA :", cuda)
if os.environ.get("REQUIRE_CUDA", "1") != "0":
    assert cuda, "CUDA indisponible"
# pandas ne cherche pyarrow qu'à la première lecture parquet : on l'importe explicitement, puis le constructeur
# (et donc toutes ses dépendances), pour échouer ici plutôt que dans un processus de lecture
for name in ("pyarrow", "node_build"):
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
    "$PY" - "$CKPT" "$TRACK" <<'PYEOF'
import sys
from pathlib import Path
ckpt, track = Path(sys.argv[1]), Path(sys.argv[2])
ok = ckpt.is_file()
print("point de reprise :", ckpt, "OK" if ok else "ABSENT")
months = [f"{y}-{m:02d}" for y in (2016, 2017, 2018) for m in range(1, 13)]
missing = [m for m in months if not (track / m / "DONE").exists()]
print(f"tracker : {36 - len(missing)}/36 mois DONE", f"(manquants : {missing[:6]})" if missing else "")
data = Path("DATA")
files = {y: len(list(data.glob(f"NW_rainfall_{y}/rainfall-NW-{y}-*/rainfall_NW_*.npz"))) for y in (2016, 2017, 2018)}
print("fichiers npz :", files)
sys.exit(0 if ok and not missing and all(files.values()) else 1)
PYEOF
}

smoke() {
    local w
    for w in $WORKERS_LIST; do
        "$PY" src/node_build.py --start "${SMOKE_DAY:0:7}" --end "${SMOKE_DAY:0:7}" \
            --start-time "${SMOKE_DAY}T00:00" --end-time "${SMOKE_DAY}T23:55" --tracker-dir "$TRACK" \
            --ckpt "$CKPT" --out "$SMOKE/w$w" --device "$DEV" --workers "$w" --threshold "$THRESHOLD" \
            --batch-px "$BATCH_PX" --overwrite --smoke-report "$SMOKE/w$w.json" || return 1
    done
    "$PY" - "$WORKERS_LIST" <<'PYEOF'
import hashlib, json, os, sys
smoke = os.environ["SMOKE"]
digests = {}
for w in sys.argv[1].split():
    r = json.load(open(f"{smoke}/w{w}.json"))
    print(f"W={w} : {r['frames_per_s']:.2f} cartes/s, {r['ms_per_cell_encode']:.2f} ms/cellule, "
          f"attente GPU {r['wait_fraction']:.0%}, pic CUDA {r['peak_cuda_mb']:.0f} Mo, "
          f"mémoire dispo min {r['min_mem_available_mb']} Mo, pic RSS {r['peak_rss_mb']} Mo "
          f"-> projection {r['projected_hours_full']:.1f} h")
    month = sorted(d for d in os.listdir(f"{smoke}/w{w}") if d[:2] == "20")[0]
    digests[w] = tuple(hashlib.sha256(open(f"{smoke}/w{w}/{month}/{f}", "rb").read()).hexdigest()
                       for f in ("nodes.parquet", "latent.npy", "sources.npy"))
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
out, track = Path(os.environ["OUT"]), Path(os.environ["TRACK"])
nodes = load_nodes(out)
tracked = sum(json.load(open(p))["tracked_cells"] for p in sorted(track.glob("20*/month_summary.json")))
months = sorted(nodes.month.unique())
print(f"{len(months)} mois, {len(nodes):,} nœuds ; cellules suivies du tracker (36 mois) : {tracked:,}")
print("K : médiane", nodes.K.median(), "| moyenne", round(nodes.K.mean(), 2), "| K = 0 :", int((nodes.K == 0).sum()))
bins = pd.cut(nodes.area_px, [0, 50, 200, 1000, 5000, 10**9], right=False,
              labels=["35-49", "50-200", "200-1000", "1000-5000", ">=5000"])
print(nodes.groupby(bins, observed=False).K.describe()[["count", "50%", "mean", "max"]].to_string())
rows = [json.load(open(out / m / "month_summary.json")) for m in months]
print(pd.DataFrame(rows)[["month", "frames", "nodes", "k_zero", "encode_s", "wait_s"]].to_string(index=False))
PYEOF
}

for stage in $STAGES; do
    case $stage in
        0) run "0 entrées" check_inputs ;;
        1) run "1 smoke" smoke ;;
        2) run "2 complet" "$PY" src/node_build.py --start 2016-01 --end 2018-12 --tracker-dir "$TRACK" \
               --ckpt "$CKPT" --out "$OUT" --device "$DEV" --workers "$WORKERS" --threshold "$THRESHOLD" \
               --batch-px "$BATCH_PX" --resume --smoke-report "$OUT/throughput.json" ;;
        3) run "3 résumé" summary ;;
        *) echo "étape inconnue : $stage" ;;
    esac
done

echo "=== bilan ($(( (SECONDS - T0) / 60 )) min)"
printf '%s\n' ${STATUS[@]+"${STATUS[@]}"}  # forme sûre sous set -u avec un tableau vide (bash 3.2)
