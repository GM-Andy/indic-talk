#!/bin/bash
# DESIGN: SyncNet v2, StableSyncNet and Synchformer on the design clips (54_design_core.py), same versions and
# shifts as 20_more_judges.py. Judge code is taken verbatim from 08_judges.sbatch. Resumable.
export PATH="${FFMPEG_BIN:-/scratch/tanmay.mohan.ug24/indicsync_v2/bin}:$PATH"   # static ffmpeg lives here; compute nodes have none
set -uo pipefail
CONDA_SH=${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}
ENV_NAME=${ENV_NAME:-indicsync2}
REPO_DIR=${REPO_DIR:-${HPCQ_SCRIPT_DIR:-$(cd "$(dirname "$0")" && pwd)}}
export REPO_DIR
export WORK=${WORK:-/scratch/$USER/indicsync_v2}
export RESULTS=${RESULTS:-${HPCQ_OUT:-$REPO_DIR/results}}
export SY_CKPT=${SY_CKPT:-23-12-23T18-33-57}
export LS_DIR=${LS_DIR:-$WORK/software/LatentSync}
export SY_DIR=${SY_DIR:-$WORK/software/Synchformer}
export SYNCNET_PY=${SYNCNET_PY:-$REPO_DIR/syncnet_kaggle_bridge.py}
export SYNCNET_PY_DIR=${SYNCNET_PY_DIR:-$WORK/software/syncnet_python}
export BRIDGE_TMP=${BRIDGE_TMP:-${HPCQ_RUN:-$WORK}/tmp_bridge}
export SAMPLE=${SAMPLE:-$REPO_DIR/results_hpc/design_manifest_dev.csv}
export SWAP_TMP=${SWAP_TMP:-${HPCQ_RUN:-$WORK}/tmp_swap}
export VERSION=${VERSION:-r100} N_SAME=${N_SAME:-3} N_CROSS=${N_CROSS:-1} LIMIT=${LIMIT:-0} SEED=${SEED:-0}
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-$WORK/cache/xdg} MPLCONFIGDIR=${MPLCONFIGDIR:-$WORK/cache/mpl}
export HF_HUB_OFFLINE=1
mkdir -p "$RESULTS" "$BRIDGE_TMP" "$SWAP_TMP" "$XDG_CACHE_HOME" "$MPLCONFIGDIR"
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1); echo "GPU: $GPU_NAME"
case "$GPU_NAME" in *H200*) [ "${ALLOW_H200:-0}" = 1 ] || { echo "Refusing H200 (set ALLOW_H200=1)." >&2; exit 1; } ;; esac
if [ -n "${VENV:-}" ]; then source "$VENV/bin/activate"; else source "$CONDA_SH"; conda activate "$ENV_NAME"; fi
[ -s "$SYNCNET_PY" ] || { echo "missing $SYNCNET_PY" >&2; exit 2; }

# Judge definitions: the 08_judges heredoc up to and including `syncnet_score = hook()`.
export JUDGE_LIB=$SWAP_TMP/judge_lib.py
sed -n "/^python - <<'PY'$/,/^syncnet_score = hook()$/p" "$REPO_DIR/08_judges.sbatch" | sed 1d > "$JUDGE_LIB"
tail -n1 "$JUDGE_LIB" | grep -q '^syncnet_score = hook()$' || { echo "could not extract judge lib" >&2; exit 2; }
export VERSIONS_DIR=${VERSIONS_DIR:-$WORK/design_versions} TMP=$SWAP_TMP/design_core
export OUT=${OUT:-$RESULTS/${OUT_NAME:-design_core}.csv}
python "$REPO_DIR/54_design_core.py"
