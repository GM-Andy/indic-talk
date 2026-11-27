#!/bin/bash
# CPU job: scoring-rule grid on the embedding dumps (prereg research/backlog/PREREG_EMBED.md, E5).
# Needs 25_embed.sbatch done (EMB_ROOT). No GPU. ~1 to 2 h on 8 cores [estimate].
#SBATCH --job-name=score_grid
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%x-%j.log
export PATH="${FFMPEG_BIN:-/scratch/tanmay.mohan.ug24/indicsync_v2/bin}:$PATH"   # static ffmpeg lives here; compute nodes have none
set -uo pipefail
REPO_DIR=${REPO_DIR:-${HPCQ_SCRIPT_DIR:-$(cd "$(dirname "$0")" && pwd)}}
WORK=${WORK:-/scratch/$USER/indicsync_v2}
VENV=${VENV:-$WORK/envs/indicsync2}
EMB_ROOT=${EMB_ROOT:-$WORK/backlog_emb}
RESULTS=${RESULTS:-${HPCQ_OUT:-$REPO_DIR/results}}
mkdir -p "$RESULTS"
export OMP_NUM_THREADS=1 MPLCONFIGDIR=$WORK/cache/mpl
"$VENV/bin/python" "$REPO_DIR/25c_score_grid.py" "$EMB_ROOT" "${VERSIONS_DIR:-$WORK/versions}" \
  "${SAMPLE:-$REPO_DIR/results_hpc/judge_sample.csv}" "$REPO_DIR/results_hpc" "$RESULTS" "${N_DONOR:-5}" "${NPROC:-8}"
