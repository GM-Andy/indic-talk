#!/bin/bash
# Long-lived GPU worker on the faculty association tapas.pandit (qos faculty: 5 d wall, 8 GPUs and 20 jobs per user).
# Pick the slice with --gres (gpu:2g.48gb:1, gpu:1g.24gb:1) at submit time. Same as worker.sbatch.
#SBATCH --account=tapas.pandit
#SBATCH --qos=faculty
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=24:00:00
set -uo pipefail
T=/scratch/tanmay.mohan.ug24/indicsync_v2
export BACKLOG=${BACKLOG:-/scratch/$USER/hpcq/backlog} VENV=${VENV:-$T/envs/indicsync2}
export XDG_CACHE_HOME=$T/cache/xdg MPLCONFIGDIR=$T/cache/mpl HF_HOME=$T/cache/huggingface HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
( while sleep 60; do echo "$(date +%T) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)"; done ) > "$HPCQ_OUT/gpu_usage.log" 2>&1 &
mon=$!
PY=$(command -v python3); [ -x "$VENV/bin/python" ] && PY=$VENV/bin/python
"$PY" "$HPCQ_CODE/hpcq/worker.py" 2>&1 | tee "$HPCQ_OUT/worker.log"
kill $mon 2>/dev/null
