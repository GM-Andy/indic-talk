#!/bin/bash
# Read-only: ship VoxBlink2 sample/status CSVs (clip -> video, times) for the audit controls.
set -u
W=/scratch/$USER/indicsync_v2
O=${HPCQ_OUT:-.}
ls -la $W/vb2/dl/ 2>&1 | head -30
for c in $W/vb2/dl/*.csv $W/vb2/*.csv; do [ -e "$c" ] && cp "$c" "$O/" && echo "copied $c"; done
ls $W | head -60
