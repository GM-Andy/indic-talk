#!/bin/bash
# Login node, read-only: can offset heads find the audio shift with another speaker's video or no video?
# (scripts/debug_sf_leak.py on Split-A val clips). Env CKPTS=comma list relative to articsync_v3/checkpoints.
W=/scratch/$USER/indicsync_v2; C=$W/articsync_v3/checkpoints
L=${CKPTS:-SF-ML_s0.pt,SF-ML-WS_s0.pt,old_ws2/SF-ML-WS_s0.pt,SF-ML-WS2-lr1.5e-4_s0.pt,SF-ML-Obj-WS_s0.pt,SF-SFEnc-LRS3-lr1.5e-4_s0.pt,SF-SFEnc-AS-lr1.5e-4_s0.pt}
args=(); for c in ${L//,/ }; do args+=("$C/$c"); done
OMP_NUM_THREADS=8 "$W/envs/indicsync2/bin/python" -u "$HPCQ_CODE/scripts/debug_sf_leak.py" "$W" "${args[@]}" 2>&1 | grep -v -i warn
