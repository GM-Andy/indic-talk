#!/bin/bash
# Login node (has internet): fetch MFA acoustic models and dictionaries for zh, ko, hi so the design
# reference (hpc_next/51_native_offset.py) can cover them. Compute nodes are offline.
# Needs the MFA env from hpcq/login/viseme_setup.sh ($WORK/mfa_env). Idempotent. Writes the list of
# models MFA offers and what it fetched to $HPCQ_OUT/mfa_models.txt. Fails soft per language: a missing
# model is reported, not hidden. Env: WORK.
set -uo pipefail
WORK=${WORK:-/scratch/tanmay.mohan.ug24/indicsync_v2}
OUT=${HPCQ_OUT:-$WORK/mfa_models_out}; mkdir -p "$OUT"
export MFA_ROOT_DIR=$WORK/mfa_root PATH="$WORK/mfa_env/bin:$PATH"
export HOME_CACHE=$WORK/cache XDG_CACHE_HOME=$WORK/cache
command -v mfa >/dev/null || { echo "no mfa in $WORK/mfa_env (run viseme_setup.sh first)" >&2; exit 2; }
{
  echo "== available acoustic models";   mfa model download acoustic 2>&1 | head -80
  echo "== available dictionaries";      mfa model download dictionary 2>&1 | head -80
} > "$OUT/mfa_models.txt"
try() {  # kind name
  if mfa model download "$1" "$2" >> "$OUT/mfa_models.txt" 2>&1; then echo "OK   $1 $2" | tee -a "$OUT/mfa_models.txt"
  else echo "FAIL $1 $2" | tee -a "$OUT/mfa_models.txt"; fi
}
for m in mandarin_mfa korean_mfa hindi_mfa; do try acoustic "$m"; done
for d in mandarin_china_mfa korean_mfa hindi_mfa; do try dictionary "$d"; done
echo "== installed"; ls "$MFA_ROOT_DIR/pretrained_models/acoustic" "$MFA_ROOT_DIR/pretrained_models/dictionary" 2>&1 | tee -a "$OUT/mfa_models.txt"
