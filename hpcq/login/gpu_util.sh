#!/bin/bash
# Read-only: GPU and CPU utilisation inside each live worker job (srun --overlap), 3 samples 2 s apart.
# Usage: gpu_util.sh JOBID [JOBID ...]
for J in "$@"; do
  echo "################ worker job $J"
  srun --jobid="$J" --overlap -N1 -n1 bash -c '
    nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader -l 2 -c 3 2>&1
    echo "-- processes (gpu mem):"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>&1 | head -20
    echo "-- cpu:"; top -b -n1 | head -4 | tail -3
    echo "-- load:"; cat /proc/loadavg; nproc' 2>&1 | tail -30
done
