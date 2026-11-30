# Sourced by every job. Set WORK to your data root (layout in data/README.md).
set -euo pipefail
: "${WORK:?set WORK to the data root}"
export TORCH_HOME="$WORK/cache/torch" XDG_CACHE_HOME="$WORK/cache/xdg" HF_HOME="$WORK/cache/huggingface"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # compute nodes have no internet; weights are pre-downloaded
export PYTHONPATH="$SLURM_SUBMIT_DIR:$WORK/software/modern/pylib:${PYTHONPATH:-}"
PY="${PY:-python}"
cd "$SLURM_SUBMIT_DIR"
