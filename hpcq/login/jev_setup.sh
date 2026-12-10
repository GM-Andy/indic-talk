#!/bin/bash
# Login-node setup for the decision-model head (ArticSync fix/DM_HEAD.md). Compute nodes have no internet.
# 1. Qwen-Audio-3.1-Jev-Tiny, official repo FunAudioLLM, pinned revision, into WORK/software/jev/tiny.
# 2. A separate uv venv WORK/envs/jev (python 3.11, torch cu124, transformers 5.3.0); the shared venv is untouched.
# 3. CPU check: load the model, print module tree summary, run the language backbone on inputs_embeds.
# Idempotent. Weights never leave scratch.
set -euo pipefail
WORK=${WORK:-/scratch/$USER/indicsync_v2}
J=$WORK/software/jev/tiny; V=$WORK/envs/jev
export HF_HOME=$WORK/cache/huggingface XDG_CACHE_HOME=$WORK/cache/xdg UV_CACHE_DIR=$WORK/cache/uv MPLCONFIGDIR=$WORK/cache/mpl
export PATH=$WORK/bin:$HOME/.local/bin:$PATH
mkdir -p "$J" "$UV_CACHE_DIR"
REV=f4175255f4c0d62389bab13ec17057b531af072e
B=https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny/resolve/$REV
for f in HF_EXPORT_COMPLETE.json LICENSE audio_jev.py config.json configuration_jev.py feature_extraction_jev.py \
         mel_filters.npz merges.txt model.safetensors.index.json modeling_jev.py modeling_jev_decision.py \
         part-00001.safetensors pipeline_jev.py preprocessor_config.json tokenizer.json tokenizer_config.json vocab.json; do
  [ -s "$J/$f" ] || { echo "download $f"; curl -fsSL --retry 3 -o "$J/$f.part" "$B/$f" && mv "$J/$f.part" "$J/$f"; }
done
du -sh "$J"
command -v uv >/dev/null || { echo "uv missing"; exit 2; }
[ -x "$V/bin/python" ] || uv venv -q -p 3.11 "$V"
uv pip install -q -p "$V/bin/python" --index-url https://download.pytorch.org/whl/cu124 "torch==2.6.0"
uv pip install -q -p "$V/bin/python" "transformers==5.3.0" safetensors numpy pandas soundfile einops
"$V/bin/python" - "$J" <<'PY'
import sys, torch, transformers
from transformers import AutoModel
p = sys.argv[1]
print("torch", torch.__version__, "transformers", transformers.__version__)
m = AutoModel.from_pretrained(p, trust_remote_code=True, dtype=torch.float32)
n = sum(x.numel() for x in m.parameters()); print("params", n)
for name, mod in m.named_children():
    print("child", name, type(mod).__name__, sum(x.numel() for x in mod.parameters()))
lm = None
for name, mod in m.named_modules():
    if hasattr(mod, "embed_tokens") and hasattr(mod, "layers"):
        lm = mod; print("backbone", name, type(mod).__name__, len(mod.layers)); break
heads = [n for n, _ in m.named_modules() if any(k in n.lower() for k in ("choice", "noul", "score", "decision"))]
print("head modules", heads[:20])
x = torch.randn(2, 40, m.config.hidden_size)
with torch.no_grad():
    out = lm(inputs_embeds=x)
print("backbone out", tuple(out.last_hidden_state.shape))
PY
echo JEV_SETUP_OK
