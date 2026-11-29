#!/bin/bash
#SBATCH --job-name=fs_articsync_p1
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
set -euo pipefail

export WORK="${WORK:-/scratch/$USER/indicsync_v2}"
export PATH="$WORK/bin:$PATH"
VENV="${VENV:-$WORK/envs/indicsync2}"
source "$VENV/bin/activate"
CODE="${HPCQ_CODE:-$(cd "$(dirname "$0")/.." && pwd)}"
RESULTS="${RESULTS:-$WORK/factorsync/articsync_p1}"
mkdir -p "$RESULTS" "$WORK/factorsync/tmp"
export TMPDIR="$WORK/factorsync/tmp"

cd "$CODE"
python -u -m factorsync.articsync_p1 --work "$WORK" --out "$RESULTS" --steps 1800 --n_boot 1000
echo "DONE_ARTICSYNC_P1"
