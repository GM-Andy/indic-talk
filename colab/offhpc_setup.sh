#!/bin/bash
# Build the HPC-equivalent judge environment on a Colab or Kaggle GPU runtime from the private
# Kaggle datasets written by hpcq/login/kaggle_export.sh, so backlog sbatch scripts run unchanged.
# Usage: offhpc_setup.sh WORK CODE_TAR [versions,langclips]
# Needs a Kaggle token at ~/.kaggle/access_token (Colab) or attached datasets under /kaggle/input.
# Pins follow hpc_next/02_env_uv.sh (python 3.10 as timm 0.6.12 fails on 3.11; torch 2.7.1 here: cu126 wheels run on T4, L4 and A100).
set -euo pipefail
WORK=$1 CODE_TAR=$2 WHAT=${3:-versions}
KUSER=${KUSER:-iztanmaymohan}
mkdir -p "$WORK"/{software,cache,bin,dl} "$WORK/code"
if [ -d "$CODE_TAR" ]; then cp -r "$CODE_TAR"/. "$WORK/code"; else tar -xf "$CODE_TAR" -C "$WORK/code"; fi  # Kaggle unpacks tars
command -v uv >/dev/null || pip install -q uv
VENV=$WORK/venv
if [ ! -x "$VENV/bin/python" ]; then
  uv venv -q --python 3.10 "$VENV"
  uv pip install -q --python "$VENV/bin/python" --index-url https://download.pytorch.org/whl/cu126 \
    torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1
  uv pip install -q --python "$VENV/bin/python" numpy==1.26.4 scipy==1.11.4 pandas==2.1.4 \
    opencv-python-headless==4.9.0.80 einops==0.7.0 omegaconf==2.3.0 diffusers==0.32.2 \
    transformers==4.48.0 timm==0.6.12 huggingface-hub==0.30.2 librosa==0.10.1 \
    python_speech_features==0.6 decord==0.6.0 "av<13" pyworld==0.3.5 scikit-image==0.22.0 \
    statsmodels==0.14.1 tqdm
fi
# Same static ffmpeg build as the HPC (7.0.2), since video edits re-encode with libx264.
if [ ! -x "$WORK/bin/ffmpeg" ]; then
  curl -fsSL https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz | tar -xJ -C "$WORK/dl"
  cp "$WORK"/dl/ffmpeg-*-amd64-static/{ffmpeg,ffprobe} "$WORK/bin/"; "$WORK/bin/ffmpeg" -version | head -1 | grep -q "version 7.0.2" || echo "WARNING: ffmpeg is not 7.0.2 (HPC build)" >&2
fi
fetch() {  # slug -> dir with its files
  local slug=$1 d
  d=$(find /kaggle/input -maxdepth 4 -type d -name "$slug" 2>/dev/null | head -1 || true)
  if [ -z "$d" ]; then
    d=$WORK/dl/$slug; mkdir -p "$d"
    # access tokens need kaggle >= 1.8 (python >= 3.11), so not the 3.10 venv's CLI
    # a new dataset version 404s until Kaggle has built its archive: retry for up to 30 min
    for k in $(seq 1 30); do
      [ -n "$(ls "$d")" ] && break
      uvx -q --python 3.12 --with six kaggle datasets download -q -p "$d" --unzip "$KUSER/$slug" >&2 || sleep 60
    done
  fi
  echo "$d"
}
# Kaggle unpacks uploaded tars into file trees; handle both forms.
place() {  # dataset_dir tar_name top_dir dest_parent
  if [ -f "$1/$2" ]; then tar -xf "$1/$2" -C "$4"
  elif s=$(find "$1" -maxdepth 2 -type d -name "$3" | head -1) && [ -n "$s" ]; then rm -rf "$4/$3"; ln -s "$s" "$4/$3"
  else echo "missing $3 in $1" >&2; return 1; fi
}
J=$(fetch indicsync-judgesw)
for r in syncnet_python LatentSync Synchformer; do place "$J" software.tar "$r" "$WORK/software" || [ -d "$WORK/software/$r" ]; done
[ -f "$J/torch_cache.tar" ] && tar -xf "$J/torch_cache.tar" -C "$WORK/cache"; [ -d "$J/torch" ] && ln -sfn "$J/torch" "$WORK/cache/torch"
if [[ ,$WHAT, == *,versions,* ]]; then V=$(fetch indicsync-versions); place "$V" versions.tar versions "$WORK"; fi
if [[ ,$WHAT, == *,langclips,* ]]; then L=$(fetch indicsync-langclips); place "$L" lang_clips.tar lang_clips "$WORK"; fi
if [[ ,$WHAT, == *,vb2,* ]]; then ln -sfn "$(fetch indicsync-voxblink2-clips)" "$WORK/vb2_ds"; fi
if [[ ,$WHAT, == *,bkversions,* ]]; then B=$(fetch indicsync-bkversions); place "$B" bk_versions.tar bk_versions "$WORK"; fi
# rep_judges.sbatch weights dir, as on the HPC
SY=${SY_CKPT:-23-12-23T18-33-57}
W=$WORK/rep_weights; mkdir -p "$W"
ln -sf "$WORK/software/syncnet_python/data/syncnet_v2.model" "$W/syncnet_v2.model"
ln -sf "$WORK/software/syncnet_python/detectors/s3fd/weights/sfd_face.pth" "$W/sfd_face.pth"
ln -sf "$WORK/software/LatentSync/checkpoints/stable_syncnet.pt" "$W/stable_syncnet.pt"
ln -sf "$WORK/software/Synchformer/logs/sync_models/$SY/$SY.pt" "$W/sy.pt"
ln -sf "$WORK/software/Synchformer/logs/sync_models/$SY/cfg-$SY.yaml" "$W/sy_cfg.yaml"
( cd "$WORK/software" && sha256sum syncnet_python/data/syncnet_v2.model syncnet_python/detectors/s3fd/weights/sfd_face.pth \
    LatentSync/checkpoints/stable_syncnet.pt "Synchformer/logs/sync_models/$SY/$SY.pt" ) > "$WORK/weights_sha256.txt" 2>&1 || true
"$VENV/bin/python" -c "import torch, pyworld, librosa; print('torch', torch.__version__, torch.cuda.get_device_name(0))"
"$WORK/bin/ffmpeg" -version | head -1
echo SETUP_OK
