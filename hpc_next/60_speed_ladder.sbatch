#!/bin/bash
# GPU job: processing-matched speed ladder r087 r099 r101 r115 and mouth warps k170 k200
# (60_speed_ladder.py; red team research/swarm/redteam_verdict.md). RIFE needs a GPU (~3 GB).
# Cost [estimate]: ~8 s per clip x version (RIFE + encode, warps on CPU), 604 clips x 6 ~ 8 h of one
# lane, so run SHARD=i/4 (~2 h each). Resumable. Writes DONE_<i>of<k> per finished shard.
# Smoke: LIMIT=2 SHARD=0/1 OUT_VERSIONS=$WORK/versions_ladder_smoke
#SBATCH --job-name=speedladder
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=slurm-%x-%j.log
set -uo pipefail
REPO_DIR=${REPO_DIR:-${HPCQ_SCRIPT_DIR:-$(cd "$(dirname "$0")" && pwd)}}
export WORK=${WORK:-/scratch/$USER/indicsync_v2}
VENV=${VENV:-$WORK/envs/indicsync2}
export OUT_VERSIONS=${OUT_VERSIONS:-$WORK/versions_ladder}
export SAMPLE=${SAMPLE:-$REPO_DIR/results_hpc/judge_sample.csv} SHARD=${SHARD:-0/1}
export RIFE_DIR=${RIFE_DIR:-$WORK/software/Practical-RIFE}
export RESULTS=${RESULTS:-${HPCQ_OUT:-$REPO_DIR/results}}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MPLCONFIGDIR=$WORK/cache/mpl XDG_CACHE_HOME=$WORK/cache/xdg
export PATH=${FFMPEG_BIN:-$WORK/bin}:$PATH
mkdir -p "$OUT_VERSIONS" "$RESULTS"
command -v ffmpeg >/dev/null || { echo "ffmpeg not on PATH" >&2; exit 2; }
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1); echo "GPU: $GPU_NAME"
case "$GPU_NAME" in *H200*) [ "${ALLOW_H200:-0}" = 1 ] || { echo "Refusing H200 (set ALLOW_H200=1)." >&2; exit 1; } ;; esac
"$VENV/bin/python" "$REPO_DIR/60_speed_ladder.py"; rc=$?
exit $rc
