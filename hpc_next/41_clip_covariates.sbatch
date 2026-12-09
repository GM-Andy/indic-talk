#!/bin/bash
# Audit control 3: per-clip nuisance covariates (research/audit/clip_covariates.py), CPU only.
# Env: TABLE, SHARD i/k, OUT_NAME, OUT. Resumable.
#SBATCH --job-name=clip_cov
#SBATCH --account=general
#SBATCH --qos=general
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
export PATH="${FFMPEG_BIN:-/scratch/tanmay.mohan.ug24/indicsync_v2/bin}:$PATH"
set -uo pipefail
REPO_DIR=${REPO_DIR:-${HPCQ_SCRIPT_DIR:-$(cd "$(dirname "$0")" && pwd)}}
CODE=${HPCQ_CODE:-$REPO_DIR/..}
export WORK=${WORK:-/scratch/$USER/indicsync_v2}
OUT=${OUT:-${HPCQ_OUT:-$WORK/audit_out}}
export MPLCONFIGDIR=$WORK/cache/mpl XDG_CACHE_HOME=$WORK/cache OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
mkdir -p "$OUT" "$MPLCONFIGDIR"
source "${VENV:-$WORK/envs/indicsync2}/bin/activate"
OUT_NAME=${OUT_NAME:-cov_$(echo "${SHARD:-0/1}" | tr / of)}
python "$CODE/research/audit/clip_covariates.py" --table "$TABLE" --out "$OUT/$OUT_NAME.csv" --shard "${SHARD:-0/1}"
rc=$?
python -c "import pandas as pd,sys; d=pd.read_csv('$OUT/$OUT_NAME.csv'); print(len(d), 'rows; errors', d.error.notna().sum()); print(d.describe().round(2).to_string())"
exit $rc
