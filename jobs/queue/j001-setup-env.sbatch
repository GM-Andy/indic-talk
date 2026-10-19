#!/bin/bash
# lipaudit: kind=login
# lipaudit: after=j000-env-check
#SBATCH --time=02:00:00
# Installs uv (pinned release), Python 3.11 venv, CUDA torch, requirements; downloads weights and
# the open TalkVid-Bench split and TalkVid metadata into @WORK@. Runs on the login node (internet).
set -euo pipefail
W=@WORK@; OUT=@RUN@; mkdir -p "$W/bin" "$W/weights" "$W/data" "$OUT"
source @ENV@ || true

UV_VERSION=0.9.5
if ! command -v uv >/dev/null && [[ ! -x "$W/bin/uv" ]]; then
  curl -sSfL -o "$W/uv.tgz" "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-x86_64-unknown-linux-gnu.tar.gz"
  tar -xzf "$W/uv.tgz" -C "$W/bin" --strip-components=1 && rm "$W/uv.tgz"
fi
export PATH="$W/bin:$PATH"
uv --version

[[ -d "$W/venv" ]] || uv venv -p 3.11 "$W/venv"
source "$W/venv/bin/activate"
# cu124 wheels bundle their own CUDA runtime; they need an NVIDIA driver >= 550 (checked in j002)
uv pip install "torch==2.6.0" --index-url https://download.pytorch.org/whl/cu124
uv pip install -r env/requirements.txt
command -v ffmpeg || uv pip install "imageio-ffmpeg==0.6.0"   # media.ffmpeg_exe() falls back to it

HF=https://huggingface.co/ByteDance/LatentSync-1.6/resolve/main/auxiliary
for f in syncnet_v2.model sfd_face.pth; do
  [[ -s "$W/weights/$f" ]] || curl -sSfL -o "$W/weights/$f" "$HF/$f"
done
sha256sum "$W/weights/"* > "$OUT/weights.sha256"

python scripts/prep_talkvid_bench.py --dest "$W/data/talkvid_bench" --manifest "$W/data/talkvid_bench.csv"
[[ -s "$W/data/talkvid_clips.json" ]] || curl -sSfL -o "$W/data/talkvid_clips.json" \
  https://huggingface.co/datasets/FreedomIntelligence/TalkVid/resolve/main/data/filtered_video_clips.json
python -c "import torch, cv2, scipy, python_speech_features; print('imports ok', torch.__version__)" | tee "$OUT/setup_ok.txt"
