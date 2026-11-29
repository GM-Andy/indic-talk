#!/bin/bash
#SBATCH --job-name=fs_frontier
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=01:00:00
set -euo pipefail

export WORK="${WORK:-/scratch/$USER/indicsync_v2}"
export PATH="$WORK/bin:$PATH"
VENV="${VENV:-$WORK/envs/indicsync2}"
source "$VENV/bin/activate"
CODE="${HPCQ_CODE:-$(cd "$(dirname "$0")/.." && pwd)}"
RESULTS="${RESULTS:-$WORK/factorsync/frontier_lab}"
mkdir -p "$RESULTS" "$WORK/factorsync/tmp"
export TMPDIR="$WORK/factorsync/tmp"
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16
export OPENBLAS_NUM_THREADS=16

cd "$CODE"
python -m factorsync.frontier_lab --work "$WORK" --out "$RESULTS" --n_boot 1000
echo "DONE_FRONTIER_LAB"
