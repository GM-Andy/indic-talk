#!/bin/bash
# Data check: every demographics task of hpcq/backlog/datacheck.json in one CPU job (faculty QOS),
# 4 at a time, 8 threads each (hpc_next/42_demographics.sbatch per task). Resumable: rerun to finish.
#SBATCH --job-name=demog_all
#SBATCH --account=tapas.pandit
#SBATCH --qos=faculty
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=12:00:00
export WORK=${WORK:-/scratch/tanmay.mohan.ug24/indicsync_v2}
CODE=${HPCQ_CODE:-$(cd "$(dirname "$0")/.." && pwd)}
OUT=${HPCQ_OUT:-$WORK/datacheck_out}; mkdir -p "$OUT" "$WORK/datacheck/demog"
export OMP_NUM_THREADS=8
python3 - "$CODE" > "$OUT/tasks.txt" <<'PY'
import json, sys
code = sys.argv[1]
for t in json.load(open(f"{code}/hpcq/backlog/datacheck.json")):
    e = {k: v.replace("{code}", code) for k, v in t["env"].items() if k != "OUT"}
    print(" ".join(f"{k}={v}" for k, v in e.items()))
PY
run() { env $1 OUT="$WORK/datacheck/demog" bash "$CODE/hpc_next/42_demographics.sbatch" > "$OUT/$(echo "$1" | sed 's/.*OUT_NAME=\([^ ]*\).*/\1/').log" 2>&1; }
export -f run; export CODE WORK OUT
xargs -P 4 -I{} bash -c 'run "{}"' < "$OUT/tasks.txt"
cp "$WORK"/datacheck/demog/dem_*.csv "$OUT/"
for f in "$OUT"/dem_*.csv; do echo "$f $(wc -l < "$f")"; done
