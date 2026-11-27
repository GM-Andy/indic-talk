#!/bin/bash
# Judges and env on a Kaggle GPU kernel (same pins as the indicsync-judge-bench kernel).
set -x
SW=/kaggle/tmp/sw; WT=/kaggle/tmp/w; mkdir -p $SW $WT /kaggle/working/out
cd $SW
git clone -q https://github.com/joonson/syncnet_python.git && git -C syncnet_python checkout -q 907c0b5
git clone -q https://github.com/bytedance/LatentSync.git && git -C LatentSync checkout -q a229c39
git clone -q https://github.com/v-iashin/Synchformer.git && git -C Synchformer checkout -q b66668a
(cd syncnet_python && sh download_model.sh >/dev/null 2>&1)
cp syncnet_python/data/syncnet_v2.model syncnet_python/detectors/s3fd/weights/sfd_face.pth $WT/
JW=$(dirname "$(find /kaggle/input -path '*LatentSync/checkpoints/stable_syncnet.pt' 2>/dev/null | head -1)")
if [ -n "$JW" ] && [ -f "$JW/stable_syncnet.pt" ]; then ln -sf "$JW/stable_syncnet.pt" $WT/stable_syncnet.pt
else wget -q -O $WT/stable_syncnet.pt https://huggingface.co/ByteDance/LatentSync-1.5/resolve/main/stable_syncnet.pt; fi
SYP=$(find /kaggle/input -name '23-12-23T18-33-57.pt' 2>/dev/null | head -1)
if [ -n "$SYP" ]; then ln -sf "$SYP" $WT/sy.pt; cp "$(dirname "$SYP")/cfg-23-12-23T18-33-57.yaml" $WT/sy_cfg.yaml
else B=https://a3s.fi/swift/v1/AUTH_a235c0f452d648828f745589cde1219a/sync/sync_models/23-12-23T18-33-57
  wget -q -O $WT/sy.pt $B/23-12-23T18-33-57.pt; wget -q -O $WT/sy_cfg.yaml $B/cfg-23-12-23T18-33-57.yaml; fi
ls -laL $WT
pip install -q uv; uv venv -q --python 3.10 /kaggle/tmp/venv
uv pip install -q --python /kaggle/tmp/venv/bin/python --index-url https://download.pytorch.org/whl/cu126 torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1
uv pip install -q --python /kaggle/tmp/venv/bin/python numpy==1.26.4 scipy==1.11.4 pandas==2.1.4 opencv-python-headless==4.9.0.80 einops==0.7.0 omegaconf==2.3.0 diffusers==0.32.2 transformers==4.48.0 timm==0.6.12 huggingface-hub==0.30.2 librosa==0.10.1 python_speech_features==0.6 decord==0.6.0 av==12.3.0 "setuptools<70" 2>&1 | tail -3
/kaggle/tmp/venv/bin/python -c "import torch,cv2,numpy;print(torch.__version__,cv2.__version__,numpy.__version__,torch.cuda.device_count())"
nvidia-smi -L
VD=$(dirname "$(find /kaggle/input -path '*versions/en_00492' -type d 2>/dev/null | head -1)")
echo "$VD" > /kaggle/tmp/vdir; echo "versions dir: $VD, clips: $(ls $VD | wc -l)"
