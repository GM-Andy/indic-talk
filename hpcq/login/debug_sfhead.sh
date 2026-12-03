#!/bin/bash
# Login node: offset predictions of a Synchformer-style head on validation and test clips (scripts/debug_sfhead.py).
W=/scratch/$USER/indicsync_v2
OMP_NUM_THREADS=4 "$W/envs/indicsync2/bin/python" -u "$HPCQ_CODE/scripts/debug_sfhead.py" "$W" "${ARM:-SF-ML}" 2>&1 | grep -v -i warn
