#!/bin/bash
# Login node, read-only: raw feature statistics of training vs evaluation caches (scripts/feat_stats.py).
W=/scratch/$USER/indicsync_v2
"$W/envs/indicsync2/bin/python" -u "$HPCQ_CODE/scripts/feat_stats.py" "$W" 2>&1 | grep -v -i warn
