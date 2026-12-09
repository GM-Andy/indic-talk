#!/bin/bash
# Login node (has internet): set up the generators for the generator-ranking experiment
# (research/genrank/PREREG.md). Wav2Lip and Wav2Lip-GAN run in the shared indicsync2 venv;
# MuseTalk 1.5 gets its own venv (torch 2.0.1 cu118 + mmcv 2.0.1, so H200 only);
# LatentSync 1.6 reuses hpcq/login/crossdub_setup.sh. Writes READY files. Idempotent.
set -uo pipefail
WORK=${WORK:-/scratch/tanmay.mohan.ug24/indicsync_v2}
BASEPY=${BASEPY:-$WORK/envs/indicsync2/bin/python}
S=$WORK/software/genrank MENV=$WORK/envs/musetalk
export HF_HOME=$WORK/cache/huggingface XDG_CACHE_HOME=$WORK/cache/xdg PIP_CACHE_DIR=$WORK/cache/pip
export UV_CACHE_DIR=$WORK/cache/uv UV_HTTP_TIMEOUT=600 PATH=$WORK/bin:$HOME/.local/bin:$PATH
mkdir -p "$S" "$HF_HOME"
HFU=https://huggingface.co
get() {  # get URL DEST
  [ -s "$2" ] && return 0
  mkdir -p "$(dirname "$2")"
  curl -sSfL --retry 3 -o "$2.tmp" "$1" && mv "$2.tmp" "$2" || { echo "FAIL download $1"; return 1; }
}

if [ -n "${SKIP_PROBE:-}" ]; then :; else echo "== probe"
df -h /scratch | tail -1
ls -d $WORK/vb2/clips_flat && ls $WORK/vb2/clips_flat | wc -l
ls $WORK/articsync_v3/checkpoints 2>/dev/null | grep -E "^BiEncoder-1D_s[0-9].pt" ; ls $WORK/langpilot/runs 2>/dev/null | head -30
ls $WORK/software/judges 2>/dev/null | head; fi

echo "== Wav2Lip"
W=$S/Wav2Lip
[ -d "$W/.git" ] || git clone -q https://github.com/Rudrabha/Wav2Lip.git "$W"
git -C "$W" log -1 --format="Wav2Lip %h %cd"
get $HFU/Nekochu/Wav2Lip/resolve/main/wav2lip.pth "$W/checkpoints/wav2lip.pth"
get $HFU/Nekochu/Wav2Lip/resolve/main/wav2lip_gan.pth "$W/checkpoints/wav2lip_gan.pth"
get $HFU/camenduru/Wav2Lip/resolve/main/checkpoints/s3fd-619a316812.pth "$W/face_detection/detection/sfd/s3fd.pth"
# librosa >= 0.10 takes keyword arguments only
sed -i 's/librosa.filters.mel(hp.sample_rate, hp.n_fft,/librosa.filters.mel(sr=hp.sample_rate, n_fft=hp.n_fft,/' "$W/audio.py"
grep -n "filters.mel" "$W/audio.py"
(cd "$W" && "$BASEPY" -c "
import torch, audio, face_detection
from models import Wav2Lip
for n in ['wav2lip', 'wav2lip_gan']:
    ck = torch.load(f'checkpoints/{n}.pth', map_location='cpu')
    m = Wav2Lip(); m.load_state_dict({k.replace('module.', ''): v for k, v in ck['state_dict'].items()})
    print(n, 'loads', sum(p.numel() for p in m.parameters()))
import numpy as np; print('mel', audio.melspectrogram(np.zeros(16000, np.float32)).shape)
") && date > "$W/READY" && echo "Wav2Lip READY"

echo "== MuseTalk 1.5"
M=$S/MuseTalk
[ -d "$M/.git" ] || git clone -q https://github.com/TMElyralab/MuseTalk.git "$M"
git -C "$M" checkout -q c7513c27150a86d8c11222a5058940269fd06196 && git -C "$M" log -1 --format="MuseTalk %h %cd"
get $HFU/TMElyralab/MuseTalk/resolve/main/musetalkV15/musetalk.json "$M/models/musetalkV15/musetalk.json"
get $HFU/TMElyralab/MuseTalk/resolve/main/musetalkV15/unet.pth "$M/models/musetalkV15/unet.pth"
get $HFU/TMElyralab/MuseTalk/resolve/main/musetalk/musetalk.json "$M/models/musetalk/musetalk.json"
cp -n "$M/models/musetalk/musetalk.json" "$M/models/musetalk/config.json" 2>/dev/null
for f in config.json diffusion_pytorch_model.bin; do get $HFU/stabilityai/sd-vae-ft-mse/resolve/main/$f "$M/models/sd-vae/$f"; done
for f in config.json pytorch_model.bin preprocessor_config.json; do get $HFU/openai/whisper-tiny/resolve/main/$f "$M/models/whisper/$f"; done
get $HFU/yzd-v/DWPose/resolve/main/dw-ll_ucoco_384.pth "$M/models/dwpose/dw-ll_ucoco_384.pth"
get $HFU/ManyOtherFunctions/face-parse-bisent/resolve/main/79999_iter.pth "$M/models/face-parse-bisent/79999_iter.pth"
get $HFU/ManyOtherFunctions/face-parse-bisent/resolve/main/resnet18-5c106cde.pth "$M/models/face-parse-bisent/resnet18-5c106cde.pth"
cp -n "$W/face_detection/detection/sfd/s3fd.pth" "$M/musetalk/utils/face_detection/detection/sfd/s3fd.pth"
[ -x "$MENV/bin/python" ] || uv venv -q --python "$BASEPY" "$MENV" || exit 1
pipi() { uv pip install -q --python "$MENV/bin/python" "$@"; }
"$MENV/bin/python" -c "import torch; assert torch.__version__.startswith('2.0.1')" 2>/dev/null || \
  pipi torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118 || exit 1
pipi "numpy==1.23.5" diffusers==0.30.2 accelerate==0.28.0 transformers==4.39.2 huggingface_hub==0.30.2 \
  librosa==0.11.0 einops==0.8.1 soundfile==0.12.1 omegaconf ffmpeg-python imageio imageio-ffmpeg \
  opencv-python-headless==4.9.0.80 pandas scipy tqdm requests || exit 1
pipi mmengine==0.10.4 "mmcv==2.0.1" -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.0/index.html || exit 1
pipi --no-deps mmdet==3.1.0 mmpose==1.1.0 || exit 1
pipi "setuptools<70" json_tricks munkres xtcocotools matplotlib pycocotools shapely terminaltables rich termcolor addict yapf || exit 1
"$MENV/bin/python" -c "import importlib.metadata as m; m.version('opencv-python')" >/dev/null 2>&1 && \
  uv pip uninstall -q --python "$MENV/bin/python" opencv-python
# something above pulls numpy 2; pin it last (mmcv 2.0.1 and opencv 4.9 are built against numpy 1)
pipi --reinstall-package numpy --reinstall-package opencv-python-headless "numpy==1.23.5" opencv-python-headless==4.9.0.80
"$MENV/bin/python" -c "import numpy, cv2; print('numpy', numpy.__version__, 'cv2', cv2.__version__)"
(cd "$M" && CUDA_VISIBLE_DEVICES="" "$MENV/bin/python" -c "
import torch, mmcv, mmpose, mmdet, diffusers, transformers
print('torch', torch.__version__, 'cuda build', torch.version.cuda, 'mmcv', mmcv.__version__, 'mmpose', mmpose.__version__)
from musetalk.utils.preprocessing import get_landmark_and_bbox
from musetalk.utils.utils import load_all_model
from musetalk.utils.face_parsing import FaceParsing
fp = FaceParsing(left_cheek_width=90, right_cheek_width=90)
print('imports ok')
") && date > "$M/READY" && echo "MuseTalk READY"

echo "== LatentSync 1.6"
GENV=$WORK/envs/latentsync_gen G=$WORK/software/LatentSync_gen
"$GENV/bin/python" -c "import pandas" 2>/dev/null || uv pip install -q --python "$GENV/bin/python" "pandas<2.3" && echo "pandas in LatentSync venv"
if [ ! -f "$G/READY" ]; then
  [ -x "$GENV/bin/python" ] || bash "$(dirname "$0")/crossdub_setup.sh"
  # skimage in that venv was built against numpy 2 while LatentSync pins numpy 1.26.4: reinstall both from wheels
  uv pip install -q --python "$GENV/bin/python" --reinstall-package numpy --reinstall-package scikit-image \
    "numpy==1.26.4" "scikit-image==0.22.0"
  "$GENV/bin/python" -c "import numpy, skimage; print('numpy', numpy.__version__, 'skimage', skimage.__version__)"
  # insightface's cython extension in this venv needs GLIBCXX_3.4.32 (newer than the system libstdc++):
  # find a conda-built libstdc++ on scratch that has it and record its directory for the jobs
  if ! strings /lib64/libstdc++.so.6 | grep -q GLIBCXX_3.4.32; then
    for L in $(find $WORK/envs $WORK/software $WORK/mfa_env /scratch/$USER/micromamba* -maxdepth 4 -name 'libstdc++.so.6' 2>/dev/null); do
      strings "$L" | grep -q GLIBCXX_3.4.32 && { dirname "$L" > "$G/LIBSTDCXX"; break; }
    done
    if [ ! -s "$G/LIBSTDCXX" ]; then
      echo "no libstdc++ with GLIBCXX_3.4.32 found; rebuilding insightface with the system compiler"
      uv pip install -q --python "$GENV/bin/python" --no-cache --reinstall-package insightface --no-binary insightface insightface==0.7.3
    fi
  fi
  [ -s "$G/LIBSTDCXX" ] && export LD_LIBRARY_PATH=$(cat "$G/LIBSTDCXX")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} && echo "libstdc++ from $(cat "$G/LIBSTDCXX")"
  (cd "$G" && "$GENV/bin/python" -c "
from insightface.app import FaceAnalysis
app = FaceAnalysis(allowed_modules=['detection', 'landmark_2d_106'], root='checkpoints/auxiliary', providers=['CPUExecutionProvider'])
app.prepare(ctx_id=-1, det_size=(512, 512))
import diffusers, DeepCache, decord, mediapipe, torch
print('LatentSync imports ok; torch', torch.__version__)
") && date > "$G/READY" && echo "LatentSync READY"
else echo "LatentSync READY (existing)"; fi
ls -la $S/*/READY $WORK/software/LatentSync_gen/READY 2>&1
