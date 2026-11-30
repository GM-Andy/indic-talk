#!/bin/bash
# Dump time-by-lag cost volumes of two held-out clips (real, +5 shift, wrong speaker) for the report figure.
set -u
export WORK=${WORK:-/scratch/tanmay.mohan.ug24/indicsync_v2}
CODE=$(cd "$(dirname "$0")/.." && pwd)
export TORCH_HOME=$WORK/cache/torch XDG_CACHE_HOME=$WORK/cache/xdg HF_HOME=$WORK/cache/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4
export PYTHONPATH=$CODE:$CODE/scripts:$CODE/hpc_next
cd "$CODE"
"$WORK/envs/indicsync2/bin/python" -u scripts/dump_cost_volume.py --work "$WORK" \
  --ckpt "$WORK/articsync_v3/checkpoints/ArticSync-ACV-Lite_s0.pt" \
  --manifest "$WORK/articsync_v3/manifests/test_vb2_split_b1.csv" \
  --out "${OUT:-/tmp}/cost_volume_examples.csv"
