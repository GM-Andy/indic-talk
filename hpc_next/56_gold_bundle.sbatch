#!/bin/bash
# In-sync gold set: build the blind labelling bundle (research/gold/PROTOCOL.md). CPU only, no judge is run.
# Reads design dev clips ($WORK/design_versions_v2 first, then $WORK/design_versions for VoxBlink2 split A dev),
# writes $WORK/gold_v1/{bundle/,gold_bundle_v1.tar,gold_key.csv,summary.md}. Results: summary.md, bundle_manifest.json,
# gold_key.sha256 (the key itself only with SHIP_KEY=1, after labelling). Media never go to $RESULTS.
#SBATCH --job-name=gold_bundle
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=slurm-%x-%j.log
set -euo pipefail
REPO_DIR=${REPO_DIR:-${HPCQ_SCRIPT_DIR:-$(cd "$(dirname "$0")" && pwd)}}
WORK=${WORK:-/scratch/$USER/indicsync_v2}; VENV=${VENV:-$WORK/envs/indicsync2}
export PATH=$WORK/bin:$PATH MPLCONFIGDIR=$WORK/cache/mpl OMP_NUM_THREADS=1
export MP_TASK=${MP_TASK:-$WORK/software/face_landmarker.task}
export VERSION_DIRS=${VERSION_DIRS:-$WORK/design_versions_v2:$WORK/design_versions}
export RESULTS=${RESULTS:-${HPCQ_OUT:-$REPO_DIR/results}}
OUT=${GOLD_OUT:-$WORK/gold_v1}; mkdir -p "$OUT" "$RESULTS"
command -v ffmpeg >/dev/null || { echo "ffmpeg not on PATH" >&2; exit 2; }
"$VENV/bin/python" "$REPO_DIR/56_gold_bundle.py" selftest
"$VENV/bin/python" "$REPO_DIR/56_gold_bundle.py" "${MANIFEST:-$REPO_DIR/results_hpc/design_manifest_dev.csv}" "$OUT" \
  --n-per-lang "${N_PER_LANG:-100}" --langs "${LANGS:-en,ja,ko,zh}" --catch-frac "${CATCH_FRAC:-0.1}" \
  --nj "${NJ:-8}" ${SMOKE:+--smoke $SMOKE}
chmod -R go-rwx "$OUT"
ls -la "$OUT" | tee "$RESULTS/gold_out_ls.txt"
