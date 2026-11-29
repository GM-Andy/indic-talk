#!/bin/bash
#SBATCH --job-name=fs_articsync_p2
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=10
#SBATCH --mem=40G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
set -euo pipefail

export WORK="${WORK:-/scratch/$USER/indicsync_v2}"
export PATH="$WORK/bin:$PATH"
export TMPDIR="$WORK/factorsync/tmp"
export XDG_CACHE_HOME="$WORK/cache/xdg"
export TORCH_HOME="$WORK/cache/torch"
mkdir -p "$TMPDIR"

VENV="${VENV:-$WORK/envs/indicsync2}"
source "$VENV/bin/activate"
CODE="${HPCQ_CODE:-$(cd "$(dirname "$0")/.." && pwd)}"
RESULTS="${RESULTS:-$WORK/factorsync/articsync_p2}"
mkdir -p "$RESULTS"
cd "$CODE"

python -u -m factorsync.articsync_p2 --work "$WORK" --out "$RESULTS" --steps 3000 --n_boot 1000
echo "DONE_ARTICSYNC_P2"
