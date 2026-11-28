#!/bin/bash
# Read-only: GPU and CPU utilisation inside each live worker job (srun --overlap), 3 samples 2 s apart.
# Usage: gpu_util.sh JOBID [JOBID ...]
for J in "$@"; do
  echo "################ worker job $J"
  srun --jobid="$J" --overlap -N1 -n1 bash -c '
    nvidia-smi dmon -s um -c 4 2>&1 | head -8; nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader 2>&1 | head -3
    echo "-- processes (gpu mem):"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>&1 | head -20
    echo "-- cpu:"; top -b -n1 | head -4 | tail -3
    echo "-- top cpu procs:"; ps -eo pcpu,nlwp,etimes,args --sort=-pcpu -u $USER | head -12 | cut -c1-150
    echo "-- cgroup cpu:"; cat /sys/fs/cgroup/cpu.max /sys/fs/cgroup/cpu.stat 2>/dev/null | head -8
    echo "-- load:"; cat /proc/loadavg; nproc' 2>&1 | tail -30
done
