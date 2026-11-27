#!/bin/bash
# Login node (has internet): make sure faster-whisper large-v3 is complete in the HF cache on scratch.
# The earlier download left snapshots without model.bin (bk-design-mfa wrote 0 rows). Idempotent.
# Env: WORK. Writes a size listing to $HPCQ_OUT/whisper_model.txt. Fails if model.bin is missing or under 1 GB.
set -uo pipefail
WORK=${WORK:-/scratch/tanmay.mohan.ug24/indicsync_v2}; OUT=${HPCQ_OUT:-$WORK/whisper_out}; mkdir -p "$OUT"
export HF_HOME=${HF_HOME:-$WORK/cache/huggingface} XDG_CACHE_HOME=$WORK/cache
PY=${PY:-$WORK/envs/indicsync2/bin/python}
"$PY" -c "from huggingface_hub import snapshot_download as s; print(s('Systran/faster-whisper-large-v3', max_workers=2))" 2>&1 | tail -3 | tee "$OUT/whisper_model.txt"
SNAP=$(ls -d "$HF_HOME"/hub/models--Systran--faster-whisper-large-v3/snapshots/* 2>/dev/null | head -1)
if [ -z "$SNAP" ] || [ "$(stat -L -c %s "$SNAP/model.bin" 2>/dev/null || echo 0)" -lt 1000000000 ]; then
  echo "model.bin missing or small; fetching with curl" | tee -a "$OUT/whisper_model.txt"
  SNAP=${SNAP:-$HF_HOME/hub/direct_large_v3}; mkdir -p "$SNAP"
  for f in model.bin config.json tokenizer.json vocabulary.json preprocessor_config.json; do
    curl -fL --retry 3 -o "$SNAP/$f" "https://huggingface.co/Systran/faster-whisper-large-v3/resolve/main/$f" || echo "FAIL $f" | tee -a "$OUT/whisper_model.txt"
  done
fi
ls -lL "$SNAP" | tee -a "$OUT/whisper_model.txt"
[ "$(stat -L -c %s "$SNAP/model.bin" 2>/dev/null || echo 0)" -ge 1000000000 ]
