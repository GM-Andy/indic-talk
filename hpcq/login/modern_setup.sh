#!/bin/bash
# Login node (internet): everything research/modern (PREREG_MODERN.md) needs on the offline compute nodes.
#   code    MultiVSR (Prajwal, Hegde, Zisserman, ICASSP 2025) and FATE (frame-level PE-AV code), pinned commits
#   weights VTP lip feature extractor + MultiVSR lip-reading transformer (Oxford VGG), PE-AV small (Meta,
#           Apache-2.0, pinned HF revision), ZIPA-Cr-small ONNX (CC BY 4.0, pinned HF revision)
#   python  packages the shared indicsync2 venv lacks go to a private dir ($M/pylib, PYTHONPATH for these
#           jobs only; the venv itself is not modified). Pinned, installed without dependencies, then an
#           import loop adds whatever is still missing.
# Then loads every model once on CPU. Idempotent. Weights stay on scratch.
set -uo pipefail
WORK=${WORK:-/scratch/$USER/indicsync_v2}; VENV=${VENV:-$WORK/envs/indicsync2}; PY=$VENV/bin/python
CODE=${HPCQ_CODE:-$(cd "$(dirname "$0")/../.." && pwd)}
M=$WORK/software/modern; mkdir -p "$M/pylib" "$M/pe-av-small" "$M/zipa" "$WORK/cache/tmp"
export PATH=$WORK/bin:$HOME/.local/bin:$PATH UV_CACHE_DIR=$WORK/cache/uv TMPDIR=$WORK/cache/tmp MPLCONFIGDIR=$WORK/cache/mpl
get() { [ -s "$2" ] || { echo "download $(basename "$2")"; curl -fsSL --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2"; }; }
# pget URL DEST: robots.ox.ac.uk trickles at ~15 KB/s per connection from the HPC (28 Nov), so fetch
# 32 byte ranges in parallel, keep finished chunks across reruns, and check the total size.
pget() {
  [ -s "$2" ] && return 0
  local n=32 len i a b sz t0=$(date +%s)
  len=$(curl -fsSIL "$1" | tr -d '\r' | awk 'tolower($1)=="content-length:"{v=$2} END{print v}')
  [ -n "$len" ] || { echo "no length for $1"; return 1; }
  echo "pget $(basename "$2") $len bytes, $n ranges"
  for i in $(seq 0 $((n-1))); do
    a=$((len*i/n)); b=$((len*(i+1)/n-1)); sz=$((b-a+1))
    [ "$(stat -c %s "$2.c$i" 2>/dev/null || echo 0)" = "$sz" ] && continue
    ( for try in 1 2 3 4 5; do curl -fsSL -r "$a-$b" -o "$2.c$i" "$1"; [ "$(stat -c %s "$2.c$i" 2>/dev/null)" = "$sz" ] && break; done ) &
  done; wait
  for i in $(seq 0 $((n-1))); do a=$((len*i/n)); b=$((len*(i+1)/n-1))
    [ "$(stat -c %s "$2.c$i" 2>/dev/null)" = "$((b-a+1))" ] || { echo "chunk $i incomplete"; return 1; }; done
  for i in $(seq 0 $((n-1))); do cat "$2.c$i"; done > "$2.part"
  [ "$(stat -c %s "$2.part")" = "$len" ] && mv "$2.part" "$2" && rm -f "$2".c* && echo "ok $(basename "$2") in $(( $(date +%s)-t0 )) s"
}
clone() { [ -d "$2/.git" ] || git clone -q "$1" "$2"; git -C "$2" fetch -q origin 2>/dev/null; git -C "$2" checkout -q "$3" && echo "$(basename "$2") at $3"; }

echo "== code"
clone https://github.com/Sindhu-Hegde/multivsr.git "$M/multivsr" af28d8c4b687ee7e41942732eb240e0cdfff3ccd
clone https://github.com/guankaisi/FATE.git "$M/FATE" c403769027b93a94fbca2ea28b44ac902f2d968d

echo "== weights"
R=dd050762bb9704ae9cd996ca45532a98f81d817e
for f in config.json model.safetensors preprocessor_config.json processor_config.json special_tokens_map.json \
         tokenizer.json tokenizer_config.json video_preprocessor_config.json; do
  get "https://huggingface.co/facebook/pe-av-small/resolve/$R/$f" "$M/pe-av-small/$f"
done
Z=2f458a4dd4102d49d2c7e54d9ccf69c660866256
get "https://huggingface.co/anyspeech/zipa-small-crctc-300k/resolve/$Z/model.onnx" "$M/zipa/model.onnx"
get "https://huggingface.co/anyspeech/zipa-small-crctc-300k/resolve/$Z/tokens.txt" "$M/zipa/tokens.txt"
rm -f "$M/multivsr/checkpoints/feature_extractor.pth.part"   # stale single-stream partial from modern-setup-1
pget https://www.robots.ox.ac.uk/~vgg/research/vtp-for-lip-reading/checkpoints/extended_train_data/feature_extractor.pth "$M/multivsr/checkpoints/feature_extractor.pth"
pget https://www.robots.ox.ac.uk/~vgg/research/multivsr/model.pth "$M/multivsr/checkpoints/model.pth"
ls -la "$M/multivsr/checkpoints" "$M/pe-av-small" "$M/zipa" | grep -v "^total"
[ -s "$WORK/software/face_landmarker.task" ] && echo "face_landmarker.task present" || echo "WARNING: face_landmarker.task missing"

# The HPC venv is Python 3.10: transformers 5.20.2 is the last release for 3.10 (PE-AV outputs match 5.24.1
# exactly on a test clip, 28 Nov), onnxruntime 1.23.2 the last with cp310 wheels. The venv timm is too old for TimmWrapperConfig.
echo "== python packages -> $M/pylib"
"$PY" --version
PKGS="transformers==5.20.2 huggingface-hub==1.33.0 tokenizers==0.23.3 safetensors==0.8.0 hf-xet==1.8.0
einops==0.8.2 linear-attention-transformer==0.19.1 axial-positional-embedding==0.3.12 linformer==0.2.3
local-attention==1.11.2 product-key-memory==0.3.0 onnxruntime==1.23.2 flatbuffers==25.12.19
lhotse==1.33.0 lilcom cytoolz==1.2.0 toolz==1.2.0 intervaltree==3.2.1 sortedcontainers==2.4.0 tabulate==0.10.0
audioread==3.1.0 soundfile==0.14.0 typer-slim==0.24.0 shellingham==1.5.4 annotated-doc==0.0.6 typing-inspection==0.4.5 timm==1.0.31
httpx==0.28.1 httpcore==1.0.9 h11==0.16.0"
if [ "$(cat "$M/pylib/.pkgs" 2>/dev/null)" != "$PKGS" ]; then
  uv pip install -q --no-deps --target "$M/pylib" --python "$PY" $PKGS 2>&1 | tail -3; [ "${PIPESTATUS[0]}" = 0 ] && echo "$PKGS" > "$M/pylib/.pkgs"
fi
export PYTHONPATH=$M/pylib
CHK='import transformers, huggingface_hub, tokenizers, einops, linear_attention_transformer, onnxruntime, lhotse, soundfile
from lhotse.features.kaldi.extractors import Fbank
from transformers import PeAudioVideoProcessor, GPT2TokenizerFast'
for i in 1 2 3 4 5 6 7 8 9 10; do
  m=$("$PY" -c "$CHK" 2>&1 | grep -o "No module named '[^']*'" | head -1 | sed "s/No module named '\([^'.]*\).*/\1/")
  [ -z "$m" ] && break
  case "$m" in yaml) p=pyyaml;; sklearn) p=scikit-learn;; google) p=protobuf;; *) p=${m//_/-};; esac
  echo "missing module $m -> installing $p"; uv pip install -q --no-deps --target "$M/pylib" --python "$PY" "$p" 2>&1 | tail -2
done
"$PY" -c "$CHK
print('imports OK: transformers', transformers.__version__, 'onnxruntime', onnxruntime.__version__, 'lhotse', lhotse.__version__)" 2>&1 | tail -3

echo "== load every model once on CPU"
cd "$CODE/research/modern" && "$PY" - "$M" "$WORK" <<'PY' 2>&1 | grep -v -i "warn" | tail -12
import sys, numpy as np
M, W = sys.argv[1], sys.argv[2]
import feats as F
mv = F.MVSR(f"{M}/multivsr", f"{M}/multivsr/checkpoints/model.pth", f"{M}/multivsr/checkpoints/feature_extractor.pth")
fr = (np.random.default_rng(0).random((30, 224, 224, 3)) * 255).astype(np.uint8)
vtp, enc, lang = mv(fr, want_lang=True); print("MultiVSR ok", vtp.shape, enc.shape, "lang tokens", len(mv.lang_ids))
pe = F.PEAV(f"{M}/pe-av-small", f"{M}/FATE"); print("PE-AV ok", pe.video(fr[:16]).shape, pe.audio(np.zeros(16000 * 2, np.float32), 50).shape)
import onnxruntime as ort; s = ort.InferenceSession(f"{M}/zipa/model.onnx", providers=["CPUExecutionProvider"]); print("ZIPA ok", [i.name for i in s.get_inputs()])
PY
du -sh "$M"/* 2>/dev/null
echo "modern setup done"
