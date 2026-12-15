#!/bin/bash
# Per-window best lags of frozen pilot judges on pilot dev (research/relhead/winlags.py; ArticSync relfix/DESIGN.md).
# Env: JUDGES (comma list of runs under $W/runs, e.g. sn_EN_s0,sn_JA_s0), EVAL_SEL (sel = pilot dev, sel_c = wave 2).
#SBATCH --job-name=winlags
#SBATCH --account=tapas.pandit
#SBATCH --qos=faculty
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=04:00:00
set -uo pipefail
WORK=${WORK:-/scratch/tanmay.mohan.ug24/indicsync_v2}; W=$WORK/langpilot
CODE=${HPCQ_CODE:-$(cd "$(dirname "$0")/.." && pwd)}
OUT=${HPCQ_OUT:-/tmp/winlags}; mkdir -p "$OUT"
export XDG_CACHE_HOME=$WORK/cache/xdg MPLCONFIGDIR=$WORK/cache/mpl
rc=0
for J in ${JUDGES//,/ }; do
  RUN=$OUT/$J; mkdir -p "$RUN"
  "$WORK/envs/indicsync2/bin/python" -u "$CODE/research/relhead/winlags.py" --crops "$W/crops" \
    --utts "$W/sel/utts.csv,$W/sel_c/utts.csv" --judge "$W/runs/$J" --eval_utts "$W/${EVAL_SEL:-sel}/utts.csv" --out "$RUN" \
    2>&1 | grep -v -i warn | tee -a "$OUT/run.log" || rc=1
  split -b 4M -d "$RUN/winlags.csv" "$OUT/${J}_winlags.part" && for p in "$OUT/${J}"_winlags.part*; do mv "$p" "$p.txt"; done
  rm -f "$RUN/winlags.csv"
done
echo "WINLAGS_ALL_DONE rc=$rc"; exit $rc
