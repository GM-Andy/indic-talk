#!/bin/bash
# One-time login-node setup on the `hpc` account for the viseme test (compute nodes have no internet).
# 1. Link hpc5's shared data (clips, versions, preprocessed) into this account's WORK.
# 2. Add missing Python packages to the indicsync2 venv (uv).
# 3. Download faster-whisper large-v3 into HF_HOME.
# 4. micromamba + MFA 3.4.5 env + MFA models (same files as hpc_next/21_mfa_viseme.sh).
# Idempotent. Env: WORK (writable, default /scratch/$USER/indicsync_v2), DATA (hpc5 dataset dir).
set -euo pipefail
WORK=${WORK:-/scratch/$USER/indicsync_v2}; DATA=${DATA:-/scratch/rohan.gupta.ug24/indicsync_v2}
VENV=${VENV:-$WORK/envs/indicsync2}; PY=$VENV/bin/python
export HF_HOME=${HF_HOME:-$WORK/cache/huggingface}
# $HOME is over quota on this account: keep every cache on scratch
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-$WORK/cache/xdg} MPLCONFIGDIR=${MPLCONFIGDIR:-$WORK/cache/mpl} UV_CACHE_DIR=${UV_CACHE_DIR:-$WORK/cache/uv}
export MFA_ROOT_DIR=${MFA_ROOT_DIR:-$WORK/mfa_root}; mkdir -p "$MFA_ROOT_DIR"
mkdir -p "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$UV_CACHE_DIR"
echo "== 1. data links"
for d in clips versions preprocessed; do
  if [ ! -e "$WORK/$d" ]; then ln -s "$DATA/$d" "$WORK/$d"; fi
  echo "$d -> $(readlink -f "$WORK/$d"): $(ls "$WORK/$d" | wc -l) entries"
done
echo "== 2. python packages"
"$PY" --version
command -v uv >/dev/null || export PATH=$WORK/bin:$HOME/.local/bin:$PATH
if ! command -v uv >/dev/null; then
  mkdir -p "$WORK/bin"; curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$WORK/bin" UV_NO_MODIFY_PATH=1 sh
fi
need=()
for m in "pyopenjtalk:pyopenjtalk-plus" "cmudict:cmudict" "faster_whisper:faster-whisper==1.0.3" \
         "python_speech_features:python_speech_features" "mediapipe:mediapipe==0.10.14" \
         "scenedetect:scenedetect==0.6.4" "cv2:opencv-python-headless==4.10.0.84" "statsmodels:statsmodels"; do
  "$PY" -c "import ${m%%:*}" 2>/dev/null || need+=("${m#*:}")
done
if [ ${#need[@]} -gt 0 ]; then echo "installing: ${need[*]}"; uv pip install -q --python "$PY" "${need[@]}" "protobuf<5"; fi
"$PY" -c "import torch, torchaudio, faster_whisper, pyopenjtalk, cmudict, mediapipe, cv2, google.protobuf as p; print('imports ok, torch', torch.__version__, 'protobuf', p.__version__)"
echo "== 3. whisper large-v3 -> $HF_HOME"
if [ "${SKIP_WHISPER:-0}" = 1 ]; then echo "skipped (SKIP_WHISPER=1)"; else
  "$PY" -c "from huggingface_hub import snapshot_download as s; print(s('Systran/faster-whisper-large-v3'))"; fi
echo "== 4. MFA"
set -x
MFA_ENV=$WORK/mfa_env; M=$WORK/mfa_models
if [ ! -x "$MFA_ENV/bin/mfa" ]; then
  if [ ! -x "$WORK/bin/micromamba" ]; then
    mkdir -p "$WORK/bin"; curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C "$WORK" bin/micromamba
  fi
  export MAMBA_ROOT_PREFIX=$WORK/mamba
  mkdir -p "$WORK/mamba_home"; HOME=$WORK/mamba_home "$WORK/bin/micromamba" create -y -p "$MFA_ENV" -c conda-forge montreal-forced-aligner=3.4.5 python=3.11 2>&1 | tail -30
fi
"$MFA_ENV/bin/mfa" version
mkdir -p "$M"; REL=https://github.com/MontrealCorpusTools/mfa-models/releases/download
[ -f "$M/en.zip" ]  || curl -sSL -o "$M/en.zip"  $REL/acoustic-english_us_arpa-v3.0.0/english_us_arpa.zip
[ -f "$M/en.dict" ] || curl -sSL -o "$M/en.dict" $REL/dictionary-english_us_arpa-v3.0.0/english_us_arpa.dict
if [ ! -f "$M/ja_nolang.zip" ]; then
  curl -sSL -o "$M/ja.zip" $REL/acoustic-japanese_mfa-v3.0.0/japanese_mfa.zip
  (cd "$M" && rm -rf japanese_mfa && unzip -q ja.zip && "$PY" -c "
import json; p='japanese_mfa/meta.json'; m=json.load(open(p)); m['language']='unknown'; json.dump(m, open(p, 'w'))" \
   && zip -qr ja_nolang.zip japanese_mfa)
fi
ls -la "$M"
echo "== syncnet weights"; ls -la "$WORK/software/syncnet_python/data" 2>&1 | head
echo "setup done"
