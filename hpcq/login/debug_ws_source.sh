#!/bin/bash
# Login node: does a shift-then-encode head separate k = 0 by encoding pass? (scripts/debug_ws_source.py)
# Env CKPT=<checkpoint path relative to articsync_v3/checkpoints>.
W=/scratch/$USER/indicsync_v2
# wait (up to 90 min) for the old checkpoints to be set aside and the re-extraction to finish
for i in $(seq 180); do
  [ -f "$W/articsync_v3/checkpoints/${CKPT:-old_ws2/SF-ML-WS_s0.pt}" ] && [ -n "$(ls $W/articsync_v3/checkpoints/SF-ML-WS-lr* 2>/dev/null)" ] && break
  sleep 30
done
OMP_NUM_THREADS=4 "$W/envs/indicsync2/bin/python" -u "$HPCQ_CODE/scripts/debug_ws_source.py" "$W" "$W/articsync_v3/checkpoints/${CKPT:-old_ws2/SF-ML-WS_s0.pt}" 2>&1 | grep -v -i warn
