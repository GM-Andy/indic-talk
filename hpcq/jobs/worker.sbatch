#!/bin/bash
# Long-lived H200 worker: keeps this allocation and runs backlog tasks side by side
# (hpcq/worker.py). Task outputs go to BACKLOG/out/<task>/ and are shipped by
# hpcq/login/backlog_collect.sh; this job's HPCQ_OUT gets the worker log and GPU usage.
#SBATCH --account=h200_general
#SBATCH --qos=h200_general_qos
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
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
