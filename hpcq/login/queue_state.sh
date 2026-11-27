#!/bin/bash
# Read-only: this account's queued jobs with pending reasons and start estimates, and GPU use per node.
squeue -u "$USER" -o "%.8i %.12P %.20j %.8T %.10M %.10l %.20R %.20S %b %q" 2>&1
echo "== GPU nodes"
for n in $(sinfo -h -N -o "%N" | sort -u); do
  scontrol show node "$n" 2>/dev/null | grep -E "NodeName|Gres=|AllocTRES|State=" | sed 's/^ */  /' | tr '\n' ' '; echo
done
echo "== jobs on GPU nodes"
squeue -h -t R -o "%.8i %.10u %.12P %.20j %.10M %.10l %b %N" 2>&1 | grep -i gpu | head -40
