#!/bin/bash
# Kaggle kernel body: build env, fetch SyncNet + MediaPipe weights, prep clips, run 17.
# CODE = attached code dataset dir. N_CLIPS per language (0 = all).
set -euo pipefail
CODE=${CODE:-$(dirname "$(find /kaggle/input -name common.py | head -1)")}
export REPO_DIR=/kaggle/tmp/code WORK=/kaggle/tmp/work RESULTS=/kaggle/working/results
export SYNCNET_PY_DIR=/kaggle/tmp/software/syncnet_python MP_TASK=/kaggle/tmp/face_landmarker.task DEVICE=cuda
mkdir -p /kaggle/tmp/software "$WORK" "$RESULTS"; cp -r "$CODE" "$REPO_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv
bash "$REPO_DIR/kaggle/setup_env.sh" /kaggle/tmp/venv
export PY=/kaggle/tmp/venv/bin/python
SP=$($PY -c "import site;print(site.getsitepackages()[0])")
export LD_LIBRARY_PATH="$SP/nvidia/cublas/lib:$SP/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}"
git clone -q https://github.com/joonson/syncnet_python "$SYNCNET_PY_DIR"
(cd "$SYNCNET_PY_DIR" && git checkout -q 907c0b5 && mkdir -p data detectors/s3fd/weights \
  && curl -sSL -o data/syncnet_v2.model https://www.robots.ox.ac.uk/~vgg/software/lipsync/data/syncnet_v2.model \
  && curl -sSL -o detectors/s3fd/weights/sfd_face.pth https://www.robots.ox.ac.uk/~vgg/software/lipsync/data/sfd_face.pth)
curl -sSL -o "$MP_TASK" https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
T0=$(date +%s)
$PY "$REPO_DIR/kaggle/bench_prep.py" 2>&1 | grep -E "tracks|FAILED|prepared"
T1=$(date +%s)
bash "$REPO_DIR/kaggle/run_17.sh" 2>&1 | grep -E "phones|FAILED|clips|valid"
T2=$(date +%s)
echo "timing_s prep=$((T1-T0)) viseme=$((T2-T1))" | tee "$RESULTS/timing.txt"
