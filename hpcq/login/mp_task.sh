#!/bin/bash
# Login node (has internet): fetch the MediaPipe FaceLandmarker task file that common.mp_landmarks reads
# ($MP_TASK). Needed by hpc_next/51_native_offset.py via 53_design_mfa.sbatch. Idempotent.
set -uo pipefail
WORK=${WORK:-/scratch/tanmay.mohan.ug24/indicsync_v2}; OUT=${HPCQ_OUT:-$WORK/mp_task_out}; mkdir -p "$OUT" "$WORK/software"
F=$WORK/software/face_landmarker.task
[ -s "$F" ] || curl -fsSL -o "$F" https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
ls -l "$F" | tee "$OUT/mp_task.txt"; ls -l "$WORK/mfa_env/bin/mfa" 2>&1 | tee -a "$OUT/mp_task.txt"
[ -s "$F" ]
