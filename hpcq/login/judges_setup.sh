#!/bin/bash
# Login-node setup for hpc_next/20_more_judges (compute nodes have no internet).
# Downloads public weights into WORK/software/judges, converts AV-HuBERT fairseq checkpoints
# to the ReazonSpeech HF layout (no fairseq needed), installs a few pure-Python packages into
# a private PYTHONPATH dir (the shared indicsync2 venv is not modified), then loads every judge
# once on CPU. Idempotent. Weights never leave scratch. Env: WORK, VENV.
set -euo pipefail
WORK=${WORK:-/scratch/$USER/indicsync_v2}; VENV=${VENV:-$WORK/envs/indicsync2}; PY=$VENV/bin/python
JW=$WORK/software/judges; SY_DIR=${SY_DIR:-$WORK/software/Synchformer}
CODE=${HPCQ_CODE:-$(cd "$(dirname "$0")/../.." && pwd)}
export MPLCONFIGDIR=$WORK/cache/mpl HF_HOME=$WORK/cache/huggingface XDG_CACHE_HOME=$WORK/cache
mkdir -p "$JW/raw" "$JW/hf" "$JW/pylib" "$MPLCONFIGDIR"
get() { [ -s "$2" ] || { echo "download $1"; curl -fsSL --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2"; }; }

echo "== 1. Wav2Lip expert"
[ -d "$JW/Wav2Lip" ] || git clone -q https://github.com/Rudrabha/Wav2Lip.git "$JW/Wav2Lip"
git -C "$JW/Wav2Lip" checkout -q bac9a81e63ecc153202353372e5724b83d9e6322
get https://huggingface.co/Nekochu/Wav2Lip/resolve/3b29710a61ce62afe87ba6fc3f37bd85728f9af4/lipsync_expert.pth "$JW/lipsync_expert.pth"
echo "9b9936c721696446eeed353032cab242a8cf0eed8c46cde540366f6ae5493be5  $JW/lipsync_expert.pth" | sha256sum -c

echo "== 2. Synchformer AudioSet checkpoint"
E=24-01-04T16-39-21; D=$SY_DIR/logs/sync_models/$E; mkdir -p "$D"
A=https://a3s.fi/swift/v1/AUTH_a235c0f452d648828f745589cde1219a/sync/sync_models/$E
get "$A/$E.pt" "$D/$E.pt"; get "$A/cfg-$E.yaml" "$D/cfg-$E.yaml"

echo "== 3. AV-HuBERT"
R=79a71ee7ef7ece16ef8441a99384f78e2a09b5c1; JA=$JW/hf/japanese-avhubert-base; mkdir -p "$JA"
for f in config.json configuration_avhubert.py configuration_resnet.py decoder.py \
         feature_extraction_avhubert.py model.safetensors modeling_avhubert.py modeling_resnet.py \
         preprocessor_config.json; do
  get "https://huggingface.co/enactic/japanese-avhubert-base/resolve/$R/$f" "$JA/$f"
done
M=https://dl.fbaipublicfiles.com/avhubert/model
get $M/lrs3/clean-pretrain/base_lrs3_iter5.pt "$JW/raw/base_lrs3_iter5.pt"
get $M/lrs3_vox/clean-pretrain/base_vox_iter5.pt "$JW/raw/base_vox_iter5.pt"
get $M/lrs3_vox/vsr/large_vox_433h.pt "$JW/raw/large_vox_433h.pt"

echo "== 4. python packages -> $JW/pylib (PYTHONPATH only for these jobs)"
"$PY" --version
export PATH=$WORK/bin:$HOME/.local/bin:$PATH
PKGS="transformers==4.53.3 tokenizers==0.21.4 huggingface_hub==0.34.4 safetensors==0.5.3 python_speech_features==0.6"
if [ "$(cat "$JW/pylib/.pkgs" 2>/dev/null)" != "$PKGS" ]; then
  if command -v uv >/dev/null; then uv pip install -q --no-deps --target "$JW/pylib" --python "$PY" $PKGS
  else "$PY" -m pip install -q --no-deps --target "$JW/pylib" $PKGS; fi
  echo "$PKGS" > "$JW/pylib/.pkgs"
fi
PYTHONPATH=$JW/pylib "$PY" -c "import transformers, tokenizers, python_speech_features, librosa, scipy; print('transformers', transformers.__version__, 'librosa', librosa.__version__)"

echo "== 5. convert fairseq -> HF"
export PYTHONPATH=$JW/pylib:$CODE/hpc_next
for n in base_lrs3_iter5 base_vox_iter5 large_vox_433h; do
  [ -s "$JW/hf/$n/model.safetensors" ] || "$PY" -c "
import judges_extra as J; J.convert_fairseq('$JW/raw/$n.pt', '$JW/hf/$n', '$JA'); print('converted $n')"
done

echo "== 6. load every judge on CPU"
"$PY" - <<PY
import os, sys, numpy as np, torch
sys.path.insert(0, "$CODE/hpc_next")
import judges_extra as J
from safetensors.torch import load_file
J.Wav2LipExpert("$JW/Wav2Lip", "$JW/lipsync_expert.pth", "cpu"); print("wav2lip_expert ok")
for n in ("base_lrs3_iter5", "base_vox_iter5", "large_vox_433h", "japanese-avhubert-base"):
    d = "$JW/hf/" + n
    m = J.load_avhubert(d); sd = load_file(d + "/model.safetensors"); ms = m.state_dict()
    miss = [k for k in ms if k not in sd]; extra = [k for k in sd if k not in ms]
    print(n, round(sum(p.numel() for p in m.parameters()) / 1e6, 1), "M params; missing",
          len(miss), miss[:3], "unexpected", len(extra), extra[:3])
    del m
J.SynchformerJudge("synchformer_as", "$SY_DIR", "24-01-04T16-39-21", "cpu"); print("synchformer_as ok")
PY
du -sh "$JW"/* 2>/dev/null
echo "setup done"
