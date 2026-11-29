#!/bin/bash
#SBATCH --job-name=fs_articsync_ext
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=8
#SBATCH --mem=28G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
set -euo pipefail

export WORK="${WORK:-/scratch/$USER/indicsync_v2}"
export PATH="$WORK/bin:$PATH"
export XDG_CACHE_HOME="$WORK/cache/xdg"
export TORCH_HOME="$WORK/cache/torch"
export MPLCONFIGDIR="$WORK/cache/mpl"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TMPDIR="$WORK/factorsync/tmp"
export PYTHONPATH="$WORK/software/modern/pylib:${PYTHONPATH:-}"
mkdir -p "$TMPDIR" "$WORK/factorsync/articsync_feats"

VENV="${VENV:-$WORK/envs/indicsync2}"
source "$VENV/bin/activate"
CODE="${HPCQ_CODE:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$CODE"

MODES="${MODES:-eval_talkvid,eval_vb2_dev}"
for m in ${MODES//,/ }; do
  python -u -m factorsync.articsync_extract --work "$WORK" --mode "$m"
done
echo "DONE_ARTICSYNC_EXTRACT"
