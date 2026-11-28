#!/bin/bash
# CPU job: per-clip face/pose/light/age/SNR attributes (70_clip_attributes.py) for the judge benchmark. ~2 s per clip.
#SBATCH --job-name=clipattr
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%x-%j.log
set -uo pipefail
REPO_DIR=${REPO_DIR:-${HPCQ_SCRIPT_DIR:-$(cd "$(dirname "$0")" && pwd)}}
WORK=${WORK:-/scratch/$USER/indicsync_v2}; VENV=${VENV:-$WORK/envs/indicsync2}
export INSIGHT_ROOT=${INSIGHT_ROOT:-$WORK/software/LatentSync/checkpoints/auxiliary}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
OUT=${RESULTS:-${HPCQ_OUT:-$REPO_DIR/results}}; mkdir -p "$OUT"
ls "$INSIGHT_ROOT/models/buffalo_l" || echo "WARNING: buffalo_l not found under $INSIGHT_ROOT"
# insightface needs GLIBCXX_3.4.32 (see 15_ft_syncnet.sbatch)
LD_PRELOAD=${NEW_LIBSTDCXX:-$WORK/mfa_env/lib/libstdc++.so.6} "$VENV/bin/python" "$REPO_DIR/70_clip_attributes.py" "$SAMPLE" "$VERSIONS_DIR" "$OUT/${OUT_NAME:-attributes}.csv" "${VERSION:-r100}" "${SHARD:-0/1}"
n=$(($(wc -l < "$OUT/${OUT_NAME:-attributes}.csv") - 1)); echo "rows $n"; [ "$n" -gt 0 ]
