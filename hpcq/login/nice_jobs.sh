#!/bin/bash
# Lower the scheduling priority of this account's own PENDING jobs (other projects), so this
# project's jobs start first. Reversible: scontrol update jobid=ID nice=0.
# Usage: nice_jobs.sh <nice value> <jobid> [jobid ...]
set -u
n=${1:?nice}; shift
for j in "$@"; do
  st=$(squeue -h -j "$j" -u "$USER" -o %T 2>/dev/null)
  if [ "$st" = "PENDING" ]; then scontrol update jobid="$j" nice="$n" && echo "nice=$n $j";
  else echo "skip $j (state: ${st:-not mine or gone})"; fi
done
squeue -u "$USER" -o "%.8i %.20j %.8T %.9P %.6y %Q %R"
