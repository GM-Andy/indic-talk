#!/usr/bin/env bash
# One-time setup (uv venv variant of 02_env.sh for Plaksha HPC): env `indicsync2` (python 3.10), the three judge repos, the
# RIFE and TalkNet-ASD repos, and all model weights. Run on the login node (needs
# internet). Downloads ~20 GB. Safe to re-run: every step skips what is already done.
# TODO: if conda comes from a module on this cluster, `module load <conda>` first.
set -euo pipefail

ENV_NAME=${ENV_NAME:-indicsync2}
SOFTWARE=${SOFTWARE:-/scratch/$USER/indicsync_v2/software}
LS_DIR=$SOFTWARE/LatentSync
SY_DIR=$SOFTWARE/Synchformer
RIFE_DIR=$SOFTWARE/Practical-RIFE
TN_DIR=$SOFTWARE/TalkNet-ASD
SY_CKPT=${SY_CKPT:-23-12-23T18-33-57}   # the LRS3 "Full Scene" model, not AudioSet/VGGSound
HF_REPO=ByteDance/LatentSync-1.5
RIFE_URL=${RIFE_URL:-https://drive.google.com/file/d/1ZKjcbmt1hypiFprJPIKW0Tt0lr_2i7bg/view}  # 4.25
TALKNET_CKPT=${TALKNET_CKPT:-1AbN9fCf9IexMxEKXLQY2KYBlb-IhSEea}  # pretrain_TalkSet.model

# HPC variant: conda breaks on this Lustre /scratch (OSError Bad address), so use uv.
VENV=${VENV:-/scratch/$USER/venvs/$ENV_NAME}
export PATH=$HOME/.local/bin:$PATH
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -x "$VENV/bin/python" ] || uv venv --python 3.10 "$VENV"
source "$VENV/bin/activate"
pip() { uv pip "$@"; }

# torch first. cu128 because the rtx nodes are Blackwell
pip install "torch>=2.7" "torchvision>=0.22" "torchaudio>=2.7" \
    --index-url https://download.pytorch.org/whl/cu128

pip install \
    numpy==1.26.4 mediapipe==0.10.14 protobuf==4.25.3 onnx==1.16.1 \
    scipy==1.11.4 pandas==2.1.4 statsmodels==0.14.1 tabulate==0.9.0 \
    opencv-python-headless==4.9.0.80 einops==0.7.0 omegaconf==2.3.0 \
    diffusers==0.32.2 transformers==4.48.0 timm==0.6.12 huggingface-hub==0.30.2 \
    matplotlib==3.8.2 requests==2.31.0 tqdm==4.66.1 \
    decord==0.6.0 insightface==0.7.3 onnxruntime-gpu==1.21.0 face-alignment==1.4.1 \
    kornia==0.8.0 librosa==0.10.1 python_speech_features==0.6 scikit-image==0.22.0 \
    faster-whisper==1.0.3 uroman gdown==5.2.0 \
    imageio==2.31.1 imageio-ffmpeg==0.5.1 "av<13" yt-dlp \
    python_speech_features scenedetect==0.6.4 pydub
# mediapipe/insightface pull GUI OpenCV, which needs libGL (absent on the nodes): keep one headless cv2
uv pip uninstall opencv-python opencv-contrib-python opencv-python-headless || true
uv pip install --reinstall-package opencv-contrib-python-headless opencv-contrib-python-headless==4.9.0.80 numpy==1.26.4
echo "yt-dlp $(yt-dlp --version)"

# static ffmpeg into the venv (no conda)
if ! [ -x "$VENV/bin/ffmpeg" ]; then
    t=$(mktemp -d); curl -fsSL https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz | tar -xJ -C "$t"
    cp "$t"/ffmpeg-*-static/ffmpeg "$t"/ffmpeg-*-static/ffprobe "$VENV/bin/"; rm -rf "$t"
fi
ffmpeg -version | head -1

# shim so the sbatch scripts' `source $CONDA_SH; conda activate $ENV_NAME` uses the venv
cat > /scratch/$USER/venv_shim.sh <<SHIM
conda() { [ "\$1" = activate ] && source /scratch/$USER/venvs/\$2/bin/activate; }
SHIM

mkdir -p "$SOFTWARE"
[ -d "$LS_DIR/.git" ] || git clone https://github.com/bytedance/LatentSync.git "$LS_DIR"
[ -d "$SY_DIR/.git" ] || git clone https://github.com/v-iashin/Synchformer.git "$SY_DIR"
[ -d "$RIFE_DIR/.git" ] || git clone https://github.com/hzwer/Practical-RIFE.git "$RIFE_DIR"
[ -d "$TN_DIR/.git" ] || git clone https://github.com/TaoRuijie/TalkNet-ASD.git "$TN_DIR"

# Repo commits go into RUNLOG so a later run uses the same code.
for d in "$LS_DIR" "$SY_DIR" "$RIFE_DIR" "$TN_DIR"; do
    echo "$(basename "$d") commit: $(git -C "$d" rev-parse --short HEAD)"
done

# StableSyncNet (the judge) at the path LatentSync's code expects, plus insightface.
mkdir -p "$LS_DIR/checkpoints"
# huggingface-cli hit "OSError: [Errno 14] Bad address" on this Lustre once; wget is plain
[ -s "$LS_DIR/checkpoints/stable_syncnet.pt" ] || wget -q -c -O "$LS_DIR/checkpoints/stable_syncnet.pt" \
    "https://huggingface.co/$HF_REPO/resolve/main/stable_syncnet.pt"
ls -l "$LS_DIR/checkpoints/stable_syncnet.pt"
(cd "$LS_DIR" && python - <<'EOF'
from insightface.app import FaceAnalysis
FaceAnalysis(allowed_modules=["detection", "landmark_2d_106"], root="checkpoints/auxiliary",
             providers=["CPUExecutionProvider"])  # caches buffalo_l under checkpoints/auxiliary/models
print("insightface model cached")
EOF
)

# Synchformer: config + checkpoint from the authors' server (resumable). One ID, used
# by 04_judges.sbatch and 08_judges.sbatch through $SY_CKPT.
fetch() { if command -v wget >/dev/null; then wget -q -c "$1" -O "$2"; else curl -fsSL -C - "$1" -o "$2"; fi; }
SYM=$SY_DIR/logs/sync_models/$SY_CKPT
mkdir -p "$SYM"
base=https://a3s.fi/swift/v1/AUTH_a235c0f452d648828f745589cde1219a/sync/sync_models/$SY_CKPT
fetch "$base/cfg-$SY_CKPT.yaml" "$SYM/cfg-$SY_CKPT.yaml"
fetch "$base/$SY_CKPT.pt" "$SYM/$SY_CKPT.pt"

# RIFE 4.25: the Drive item is a zip with flownet.pkl and the model file; train_log/
# is where Practical-RIFE's inference_video.py looks for them.
if [ ! -f "$RIFE_DIR/train_log/flownet.pkl" ]; then
    mkdir -p "$RIFE_DIR/train_log"
    if gdown --fuzzy "$RIFE_URL" -O "$RIFE_DIR/rife_model.zip"; then
        unzip -o "$RIFE_DIR/rife_model.zip" -d "$RIFE_DIR/train_log" && rm -f "$RIFE_DIR/rife_model.zip"
    else
        echo "RIFE download FAILED. Download $RIFE_URL by hand, unzip into" \
             "$RIFE_DIR/train_log/ (needs flownet.pkl and the matching *.py)." >&2
    fi
fi
ls -l "$RIFE_DIR/train_log" 2>/dev/null | head

# TalkNet-ASD: the authors' in-the-wild checkpoint, used by 10_asd.sbatch.
[ -f "$TN_DIR/pretrain_TalkSet.model" ] || \
    gdown --id "$TALKNET_CKPT" -O "$TN_DIR/pretrain_TalkSet.model"
[ -s "$TN_DIR/pretrain_TalkSet.model" ] || echo "TalkNet checkpoint MISSING (10_asd will refuse)" >&2


# SyncNet v2 (official joonson/syncnet_python + its S3FD and syncnet_v2 weights)
SN_DIR=$SOFTWARE/syncnet_python
[ -d "$SN_DIR/.git" ] || git clone https://github.com/joonson/syncnet_python.git "$SN_DIR"
echo "syncnet_python commit: $(git -C "$SN_DIR" rev-parse --short HEAD)"
(cd "$SN_DIR" && { [ -s data/syncnet_v2.model ] && [ -s detectors/s3fd/weights/sfd_face.pth ] || sh download_model.sh; })

# MediaPipe FaceLandmarker task file (common.py reads $MP_TASK)
[ -s "$SOFTWARE/face_landmarker.task" ] || curl -fsSL -o "$SOFTWARE/face_landmarker.task" \
    https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
ls -l "$SOFTWARE/face_landmarker.task"
python - <<'EOF'
import torch, mediapipe, statsmodels, av, decord, skimage, google.protobuf
print("torch", torch.__version__, "(cuda build:", torch.version.cuda + ")")
print("protobuf", google.protobuf.__version__, "| mediapipe", mediapipe.__version__)
print("setup OK")
EOF
echo "02_env.sh done"
