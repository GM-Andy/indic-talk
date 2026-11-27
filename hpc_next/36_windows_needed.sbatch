#!/bin/bash
# CPU job D3: windows needed per language, from the 25_embed per-window embeddings (36_windows_needed.py).
# Needs 25_embed.sbatch done (EMB_ROOT). No GPU. ~20 min [estimate].
#SBATCH --job-name=winneeded
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.log
export PATH="${FFMPEG_BIN:-/scratch/tanmay.mohan.ug24/indicsync_v2/bin}:$PATH"   # static ffmpeg lives here; compute nodes have none
set -uo pipefail
REPO_DIR=${REPO_DIR:-${HPCQ_SCRIPT_DIR:-$(cd "$(dirname "$0")" && pwd)}}
WORK=${WORK:-/scratch/$USER/indicsync_v2}
VENV=${VENV:-$WORK/envs/indicsync2}
EMB_ROOT=${EMB_ROOT:-$WORK/backlog_emb}
RESULTS=${RESULTS:-${HPCQ_OUT:-$REPO_DIR/results}}
mkdir -p "$RESULTS"
"$VENV/bin/python" "$REPO_DIR/36_windows_needed.py" "$EMB_ROOT" "${SAMPLE:-$REPO_DIR/results_hpc/judge_sample.csv}" \
  "$REPO_DIR/results_hpc" "$RESULTS" "${BOOT:-2000}"
