#!/bin/bash
# Login node: fetch audeering/wav2vec2-large-robust-24-ft-age-gender into $WORK/software/agegender (curl; HF python
# downloads fail on the login node), then check the env can load it and lists where clip sets live for the data check.
set -uo pipefail
WORK=${WORK:-/scratch/$USER/indicsync_v2}; D=$WORK/software/agegender; mkdir -p "$D"
U=https://huggingface.co/audeering/wav2vec2-large-robust-24-ft-age-gender/resolve/main
for f in config.json preprocessor_config.json model.safetensors LICENSE; do
  [ -s "$D/$f" ] || curl -sSL --retry 4 -o "$D/$f" "$U/$f"
done
ls -la "$D"
"$WORK/envs/indicsync2/bin/python" -c "import torch, transformers, librosa; print('torch', torch.__version__, 'transformers', transformers.__version__, 'librosa', librosa.__version__); import librosa; print('pyin', hasattr(librosa, 'pyin'))"
echo "== langpilot"; ls "$WORK/langpilot" "$WORK/langpilot/sel" "$WORK/langpilot/sel_c" 2>&1 | head -30
echo "raw clips: $(ls "$WORK/langpilot/raw" 2>/dev/null | grep -c mp4)"
echo "== articsync manifests"; find /scratch/$USER -maxdepth 4 -type d -name manifests 2>/dev/null | head; for d in $(find /scratch/$USER -maxdepth 4 -type d -name manifests 2>/dev/null | head -5); do ls -la "$d"; done
echo "== split B"; ls -d $WORK/vb2* 2>/dev/null; ls $WORK/vb2 2>/dev/null | head
