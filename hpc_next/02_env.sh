#!/usr/bin/env bash
# One-time setup: conda env `indicsync2` (python 3.10), the three judge repos, the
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

source "$(conda info --base)/etc/profile.d/conda.sh"
if ! conda activate "$ENV_NAME" 2>/dev/null; then
    conda create -y -n "$ENV_NAME" python=3.10
    conda activate "$ENV_NAME"
fi

# torch first. cu128 because the rtx nodes are Blackwell; LatentSync pins 2.5.1, fix its code if it breaks
pip install "torch>=2.7" "torchvision>=0.22" "torchaudio>=2.7" \
    --index-url https://download.pytorch.org/whl/cu128

# study + all three judges. protobuf<5 is not optional: mediapipe 0.10.14 crashes
# with protobuf 6 ("SymbolDatabase has no attribute GetPrototype", seen 13 Nov 2026).
pip install \
    numpy==1.26.4 mediapipe==0.10.14 protobuf==4.25.3 \
    scipy==1.11.4 pandas==2.1.4 statsmodels==0.14.1 tabulate==0.9.0 \
    opencv-python-headless==4.9.0.80 einops==0.7.0 omegaconf==2.3.0 \
    diffusers==0.32.2 transformers==4.48.0 timm==0.6.12 huggingface-hub==0.30.2 \
    matplotlib==3.8.2 requests==2.31.0 tqdm==4.66.1 \
    decord==0.6.0 insightface==0.7.3 onnxruntime-gpu==1.21.0 face-alignment==1.4.1 \
    kornia==0.8.0 librosa==0.10.1 python_speech_features==0.6 scikit-image==0.22.0 \
    faster-whisper==1.0.3 uroman gdown==5.2.0 \
    imageio==2.31.1 imageio-ffmpeg==0.5.1 av==10.0.0 yt-dlp
# TODO: yt-dlp is unpinned on purpose (frequent releases); record `yt-dlp --version` in RUNLOG.
# TODO: av==10.0.0 is the oldest PyAV with python 3.10 wheels. Synchformer was validated
#   with av 8.1.0/9.0.0; if its numbers look off, check a few clips against its example.py.
# TODO: insightface 0.7.3 builds from source; if pip fails, `conda install -y -c conda-forge \
#   gcc_linux-64 gxx_linux-64` and re-run.
# TODO: faster-whisper 1.0.3 pulls ctranslate2; if the cluster driver is old, check
#   `python -c "import ctranslate2; print(ctranslate2.__version__)"` on a GPU node.

conda install -y -c conda-forge ffmpeg    # every job shells out to ffmpeg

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
huggingface-cli download $HF_REPO stable_syncnet.pt --local-dir "$LS_DIR/checkpoints"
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

python - <<'EOF'
import torch, mediapipe, statsmodels, av, decord, skimage, google.protobuf
print("torch", torch.__version__, "(cuda build:", torch.version.cuda + ")")
print("protobuf", google.protobuf.__version__, "| mediapipe", mediapipe.__version__)
print("setup OK")
EOF
echo "02_env.sh done"
