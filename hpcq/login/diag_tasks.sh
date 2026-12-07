#!/bin/bash
# Read-only: show the processes of running backlog tasks on a worker job (state, wait channel, CPU, age,
# command) so a stuck task can be diagnosed before it is stopped. Usage: diag_tasks.sh WORKER_JOBID TASK_ID [...]
set -u
J=${1:?worker job id}; shift
for id in "$@"; do
  echo "== $id on job $J"
  srun --jobid="$J" --overlap -N1 -n1 bash -c '
    id="$1"
    for p in /proc/[0-9]*; do
      pid=${p#/proc/}
      if tr "\0" "\n" < $p/environ 2>/dev/null | grep -qx "HPCQ_ID=$id"; then
        ps -o pid,ppid,stat,wchan:32,etime,pcpu,rss,cmd -p $pid --no-headers 2>/dev/null | cut -c1-260
        ls -l /proc/$pid/fd 2>/dev/null | grep -E "lock|\.pt|\.pth|pipe" | head -5
      fi
    done' _ "$id" 2>&1 | head -40
done
nvidia-smi --query-compute-apps=pid,used_memory --format=csv 2>/dev/null | head; true
