#!/bin/bash
# Login node (has internet): set up LatentSync 1.6 generation for the cross-dub arm
# (research/backlog/PREREG_CROSSDUB.md). Separate venv and repo copy, so the judges' env and
# $WORK/software/LatentSync stay untouched. torch 2.7.1 cu128 runs on H200 and Blackwell.
# Writes $WORK/software/LatentSync_gen/READY when everything loads. Idempotent.
set -uo pipefail
WORK=${WORK:-/scratch/tanmay.mohan.ug24/indicsync_v2}
BASEPY=${BASEPY:-$WORK/envs/indicsync2/bin/python}
GENV=$WORK/envs/latentsync_gen G=$WORK/software/LatentSync_gen
export HF_HOME=$WORK/cache/huggingface XDG_CACHE_HOME=$WORK/cache/xdg PIP_CACHE_DIR=$WORK/cache/pip
export PATH=$WORK/bin:$PATH
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$PIP_CACHE_DIR"
[ -d "$G/.git" ] || git clone -q https://github.com/bytedance/LatentSync.git "$G"
git -C "$G" checkout -q a229c39 && echo "LatentSync $(git -C "$G" log -1 --format=%h)"
[ -x "$GENV/bin/python" ] || "$BASEPY" -m venv "$GENV"
source "$GENV/bin/activate"
python -m pip install -q --upgrade pip
python -m pip install -q torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128 || exit 1
grep -vE '^(torch|torchvision|gradio|onnxruntime-gpu|--extra-index-url)' "$G/requirements.txt" > "$WORK/cache/ls_req.txt"
python -m pip install -q -r "$WORK/cache/ls_req.txt" onnxruntime-gpu==1.22.0 || exit 1
cd "$G"
python - <<'PY' || exit 1
from huggingface_hub import hf_hub_download, snapshot_download
for f in ("whisper/tiny.pt", "latentsync_unet.pt"):
    print(hf_hub_download("ByteDance/LatentSync-1.6", f, local_dir="checkpoints"))
print(snapshot_download("stabilityai/sd-vae-ft-mse"))
from insightface.app import FaceAnalysis
app = FaceAnalysis(allowed_modules=["detection", "landmark_2d_106"], root="checkpoints/auxiliary",
                   providers=["CPUExecutionProvider"])
app.prepare(ctx_id=-1, det_size=(512, 512))
print("insightface ok")
import diffusers, DeepCache, decord, mediapipe, torch
print("imports ok; torch", torch.__version__)
PY
ls -la checkpoints checkpoints/auxiliary/models 2>/dev/null | head -20
date > "$G/READY"; echo "READY"
