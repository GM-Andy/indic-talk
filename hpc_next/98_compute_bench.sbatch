#!/bin/bash
# Compute comparison ArticSync vs Synchformer on one GPU slice.
set -u
export WORK=${WORK:-/scratch/tanmay.mohan.ug24/indicsync_v2}
CODE=$(cd "$(dirname "$0")/.." && pwd)
export TORCH_HOME=$WORK/cache/torch XDG_CACHE_HOME=$WORK/cache/xdg HF_HOME=$WORK/cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH=$CODE:$CODE/scripts:$CODE/hpc_next
cd "$CODE"
"$WORK/envs/indicsync2/bin/python" -u hpc_next/98_compute_bench.py "${OUT:-/tmp}" art
"$WORK/envs/indicsync2/bin/python" -u hpc_next/98_compute_bench.py "${OUT:-/tmp}" synch
