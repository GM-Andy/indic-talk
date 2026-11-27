#!/bin/bash
# Stop running backlog tasks on a live worker job (SIGTERM to their process group); the worker then
# records them as failed. Requeue them with backlog_publish REQUEUE=id1,id2.
# Usage: stop_tasks.sh WORKER_JOBID TASK_ID [TASK_ID ...]
set -u
J=${1:?worker job id}; shift
for id in "$@"; do
  echo "== $id on job $J"
  srun --jobid="$J" --overlap -N1 -n1 bash -c '
    id="$1"; found=0
    for p in /proc/[0-9]*; do
      pid=${p#/proc/}
      if tr "\0" "\n" < $p/environ 2>/dev/null | grep -qx "HPCQ_ID=$id"; then
        pg=$(ps -o pgid= -p $pid 2>/dev/null | tr -d " ")
        [ -n "$pg" ] && { echo "pgid $pg"; kill -TERM -- -$pg 2>&1; found=1; break; }
      fi
    done
    [ $found = 1 ] || echo "no process found for $id"' _ "$id" 2>&1 | tail -5
done
