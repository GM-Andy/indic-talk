#!/bin/bash
# Login node: score distributions of an offset-classification head on vb2_dev (scripts/debug_sf_scores.py).
# Env CKPT=<checkpoint path relative to articsync_v3/checkpoints>.
W=/scratch/$USER/indicsync_v2
for i in $(seq 200); do [ -f "$W/articsync_v3/checkpoints/${CKPT:-old_ws2/SF-ML-WS_s0.pt}" ] && break; sleep 30; done  # wait up to 100 min
OMP_NUM_THREADS=8 "$W/envs/indicsync2/bin/python" -u "$HPCQ_CODE/scripts/debug_sf_scores.py" "$W" "$W/articsync_v3/checkpoints/${CKPT:-old_ws2/SF-ML-WS_s0.pt}" 2>&1 | grep -v -i warn
