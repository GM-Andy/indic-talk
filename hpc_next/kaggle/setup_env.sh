#!/bin/bash
# Build a py3.10 venv for the viseme test (Kaggle or local). Usage: setup_env.sh VENV TORCH_INDEX
set -euo pipefail
VENV=$1; IDX=${2:-https://download.pytorch.org/whl/cu126}
command -v uv >/dev/null || pip install -q uv
uv venv -q --python 3.10 "$VENV"
uv pip install -q --python "$VENV/bin/python" --index-url "$IDX" torch==2.7.1 torchaudio==2.7.1
uv pip install -q --python "$VENV/bin/python" "numpy<2" pandas scipy opencv-python-headless==4.10.0.84 \
  mediapipe==0.10.14 protobuf==4.25.3 faster-whisper==1.0.3 python_speech_features scenedetect==0.6.4 \
  pyopenjtalk-plus cmudict huggingface_hub statsmodels requests
