#!/bin/bash
# Score VoxBlink2 split A shards 3-5 (753 clips) with the six extra judges (PREREG_JUDGES.md) on a
# Judge code (20_more_judges.py, judges_extra.py, judges_setup.sh, PREREG_JUDGES.md) is NOT in this repo branch: copy it from commit baf1327 of claude/project-thread-t11g1y into WORK/code before running.
# Colab GPU. Run after: offhpc_setup.sh WORK CODE vb2 (software, weights, vb2_ds).
# Usage: vb2_extra_run.sh WORK OUT     Env: VB2_SPLIT (A default; B = confirmation split), SHARDS (default 3,4,5; B: 0,1,2,3,4,5), NPROC (default 3), JUDGES
set -uo pipefail
WORK=$1 OUT=$2 SHARDS=${SHARDS:-3,4,5} NPROC=${NPROC:-3}
CODE=$WORK/code VENV=$WORK/venv PY=$VENV/bin/python
mkdir -p "$OUT" "$WORK/vb2_versions"
export PATH=$WORK/bin:$HOME/.local/bin:$PATH WORK VENV HPCQ_CODE=$CODE SY_DIR=$WORK/software/Synchformer
export HF_HOME=$WORK/cache/huggingface XDG_CACHE_HOME=$WORK/cache TORCH_HOME=$WORK/cache/torch HF_HUB_OFFLINE=0
# mediapipe as on the HPC (02_env_uv.sh), with one headless cv2
uv pip install -q --python "$PY" mediapipe==0.10.14 protobuf==4.25.3 onnx==1.16.1 >/dev/null 2>&1
uv pip uninstall -q --python "$PY" opencv-python opencv-contrib-python opencv-python-headless >/dev/null 2>&1
uv pip install -q --python "$PY" opencv-contrib-python-headless==4.9.0.80 numpy==1.26.4 >/dev/null 2>&1
bash "$CODE/hpcq/login/judges_setup.sh" > "$OUT/judges_setup.log" 2>&1 || { echo "judges_setup failed"; tail -20 "$OUT/judges_setup.log"; exit 1; }
# VB2 clips (flat dir) and the fixed sample, then versions (crops, swap audio)
[ -d "$WORK/vb2_clips" ] || "$PY" "$CODE/colab/vb2_prep.py" "$WORK/vb2_ds" "$CODE/colab/vb2_wave1_sample.csv" "$WORK/vb2_clips" "$WORK/vb2_sample.csv" "$CODE/hpc_next/results_hpc/vb2_splitA_sample.csv" > "$OUT/vb2_prep.log" 2>&1
CLIP_TABLE=$CODE/hpc_next/results_hpc/vb2_split${VB2_SPLIT:-A}_sample.csv CLIPS=$WORK/vb2_clips SW=$WORK/software \
  SFD=$WORK/software/syncnet_python/detectors/s3fd/weights/sfd_face.pth OUT_VERSIONS=$WORK/vb2_versions SHARDS=$SHARDS \
  "$PY" "$CODE/colab/vb2_versions.py" > "$OUT/versions.log" 2>&1
echo VERSIONS_DONE
UIDS=$WORK/vb2_versions/uids.csv
export VERSIONS_DIR=$WORK/vb2_versions UIDS VERSIONS=r100,swap SHIFTS=0 RESULTS=$OUT/res JW=$WORK/software/judges PYTHONPATH=$WORK/software/judges/pylib
mkdir -p "$OUT/res"
for i in $(seq 0 $((NPROC-1))); do
  ( cd "$CODE/hpc_next" && SHARD=$i/$NPROC OUT_NAME=judges_extra_s$i "$PY" 20_more_judges.py > "$OUT/judges_$i.log" 2>&1; echo $? > "$OUT/judges_$i.rc" ) &
done
wait
echo ALL_DONE
