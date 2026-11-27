#!/bin/bash
# Long-lived worker on one rtx GPU (account and qos general: 12 h max; the courses account has a
# GPU-minute budget that refuses long jobs). Same as worker.sbatch.
#SBATCH --account=general
#SBATCH --qos=general
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=12:00:00
set -uo pipefail
T=/scratch/tanmay.mohan.ug24/indicsync_v2
export BACKLOG=${BACKLOG:-/scratch/$USER/hpcq/backlog} VENV=${VENV:-$T/envs/indicsync2}
export XDG_CACHE_HOME=$T/cache/xdg MPLCONFIGDIR=$T/cache/mpl HF_HOME=$T/cache/huggingface HF_HUB_OFFLINE=1
# Slice size: nvidia-smi reports the whole card (97887 MiB) on MIG slices, so read it from the Slurm gres.
if [ -z "${GPU_GB:-}" ]; then
  _g=$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null | grep -o 'gres/gpu:[0-9a-z_.]*' | head -1 | grep -oE '[0-9]+gb' | head -1 | tr -d gb)
  [ -n "$_g" ] && export GPU_GB=$(python3 -c "print(int($_g*0.92))") && echo "GPU_GB=$GPU_GB (slice ${_g}gb)"
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
( while sleep 60; do echo "$(date +%T) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)"; done ) > "$HPCQ_OUT/gpu_usage.log" 2>&1 &
mon=$!
PY=$(command -v python3); [ -x "$VENV/bin/python" ] && PY=$VENV/bin/python
"$PY" "$HPCQ_CODE/hpcq/worker.py" 2>&1 | tee "$HPCQ_OUT/worker.log"
kill $mon 2>/dev/null
