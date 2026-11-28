#!/bin/bash
# Read-only: peak and current memory of this account's running worker jobs, to size the workers' memory ledger.
for j in $(squeue -h -u "$USER" -n hpcq-worker-h200-5,hpcq-worker-h200-6,hpcq-worker-rtx-3 -o %i 2>/dev/null); do echo "job $j"; sstat -j "$j.batch" -P --format=JobID,MaxRSS,AveRSS,MaxRSSNode,AveCPU 2>&1 | head -3; sacct -j "$j" -P --format=JobID,ReqMem,MaxRSS,State 2>&1 | head -4; done
squeue -u "$USER" -o "%i %j %T %M %m" | head -12
