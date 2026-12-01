#!/bin/bash
# Synchformer accept-rule comparison (argmax vs p0) on held-out baseline CSVs. CPU only.
set -u
export WORK=${WORK:-/scratch/tanmay.mohan.ug24/indicsync_v2}
CODE=$(cd "$(dirname "$0")/.." && pwd)
cd "$CODE"
"$WORK/envs/indicsync2/bin/python" -u hpc_next/97_synch_argmax.py "${OUT:-/tmp}"
