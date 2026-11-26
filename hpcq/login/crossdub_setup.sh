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
# uv, not pip: pip fails on this login node with "OSError: [Errno 14] Bad address" on large wheels
command -v uv >/dev/null || export PATH=$WORK/bin:$HOME/.local/bin:$PATH
export UV_CACHE_DIR=$WORK/cache/uv UV_HTTP_TIMEOUT=600
[ -x "$GENV/bin/python" ] || uv venv -q --python "$BASEPY" "$GENV" || exit 1
source "$GENV/bin/activate"
pipi() { uv pip install -q --python "$GENV/bin/python" "$@"; }
pipi torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128 || exit 1
grep -vE '^(torch|torchvision|gradio|onnxruntime-gpu|--extra-index-url)' "$G/requirements.txt" > "$WORK/cache/ls_req.txt"
pipi -r "$WORK/cache/ls_req.txt" onnxruntime-gpu==1.22.0 huggingface_hub || exit 1
# compute and login nodes have no libGL: swap any GUI opencv for the headless build
v=$("$GENV/bin/python" -c "import importlib.metadata as m; print(m.version('opencv-python'))" 2>/dev/null)
[ -n "$v" ] && uv pip uninstall -q --python "$GENV/bin/python" opencv-python && pipi "opencv-python-headless==$v"
"$GENV/bin/python" -c "import importlib.metadata as m; print(m.version('opencv-contrib-python'))" >/dev/null 2>&1 \
  && uv pip uninstall -q --python "$GENV/bin/python" opencv-contrib-python && pipi opencv-contrib-python-headless
pipi opencv-python-headless
# skimage wheels built against numpy 2 break on this env's numpy 1.x ("numpy.dtype size changed")
"$GENV/bin/python" -c "import numpy; assert numpy.__version__ < '2'" 2>/dev/null && pipi --reinstall --no-deps "scikit-image==0.22.0"
cd "$G"
# weights with curl (HF python downloads hit the same Errno 14 here); the VAE goes into the HF cache
# layout so AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse") finds it offline
HFU=https://huggingface.co
mkdir -p checkpoints/whisper
for f in whisper/tiny.pt latentsync_unet.pt; do
  [ -s "checkpoints/$f" ] || curl -sSfL --retry 3 -o "checkpoints/$f.tmp" "$HFU/ByteDance/LatentSync-1.6/resolve/main/$f" && mv "checkpoints/$f.tmp" "checkpoints/$f" 2>/dev/null
  ls -la "checkpoints/$f" || exit 1
done
V=$HF_HOME/hub/models--stabilityai--sd-vae-ft-mse; mkdir -p "$V/refs" "$V/snapshots/local"; echo -n local > "$V/refs/main"
for f in config.json diffusion_pytorch_model.safetensors; do
  [ -s "$V/snapshots/local/$f" ] || curl -sSfL --retry 3 -o "$V/snapshots/local/$f" "$HFU/stabilityai/sd-vae-ft-mse/resolve/main/$f" || exit 1
done
python - <<'PY' || exit 1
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
