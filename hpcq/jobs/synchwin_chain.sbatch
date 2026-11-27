#!/bin/bash
# Synchformer window sweep in one GPU allocation (PREREG_WINDOW.md): smoke (SMOKE=3), stop if it
# has no valid rows; then the full run (INPUT=full), then INPUT=r1null, then 17b analysis.
# Saves two queue waits on a full cluster. Same code and settings as hpc_next/17_synch_window.sbatch.
#SBATCH --account=general
#SBATCH --qos=general
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
export PATH="${FFMPEG_BIN:-/scratch/tanmay.mohan.ug24/indicsync_v2/bin}:$PATH"   # static ffmpeg lives here; compute nodes have none
set -euo pipefail
H=$HPCQ_CODE/hpc_next
export HPCQ_SCRIPT_DIR=$H REPO_DIR=$H
cd "$H"
step() { echo "=== $* $(date -u +%T)"; }
step smoke; SMOKE=3 bash 17_synch_window.sbatch
ok=$("${VENV}/bin/python" -c "
import pandas as pd; d=pd.read_csv('results/synch_window_smoke.csv'); print(int((d.error.isna() & d.p_true.notna()).sum()))")
echo "smoke valid rows: $ok"; [ "$ok" -gt 0 ] || { echo "smoke produced no valid rows; stopping"; exit 1; }
step full; INPUT=full bash 17_synch_window.sbatch
step r1null; INPUT=r1null bash 17_synch_window.sbatch
step analysis
"${VENV}/bin/python" 17b_analyse_window.py results/synch_window.csv | tee "$HPCQ_OUT/window_analysis_full.txt"
{ [ -f results/synch_window_r1null.csv ] && "${VENV}/bin/python" 17b_analyse_window.py results/synch_window_r1null.csv | tee "$HPCQ_OUT/window_analysis_r1null.txt"; } || echo "r1null analysis skipped (no valid rows)"
step done
