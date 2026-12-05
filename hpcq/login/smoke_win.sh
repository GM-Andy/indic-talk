#!/bin/bash
# Login node, short CPU test on synthetic data: leak-free window arms train, need both streams, and evaluate
# (scripts/smoke_win.py). Writes only to /scratch/$USER/tmp_smoke_win.
W=/scratch/$USER/indicsync_v2
cd "$HPCQ_CODE" && OMP_NUM_THREADS=4 timeout 1500 "$W/envs/indicsync2/bin/python" -u scripts/smoke_win.py /scratch/$USER/tmp_smoke_win 2>&1 | grep -v -i warn
