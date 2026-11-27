#!/bin/bash
# Login node: fetch the Practical-RIFE 4.25 weights (public Google Drive item, same URL as
# hpc_next/02_env_uv.sh) into this account's RIFE_DIR/train_log, which 60_speed_ladder.py needs.
# Compute nodes have no internet. Idempotent: does nothing if flownet.pkl is already there.
set -uo pipefail
WORK=${WORK:-/scratch/$USER/indicsync_v2}
VENV=${VENV:-$WORK/envs/indicsync2}
RIFE_DIR=${RIFE_DIR:-$WORK/software/Practical-RIFE}
RIFE_URL=${RIFE_URL:-https://drive.google.com/file/d/1ZKjcbmt1hypiFprJPIKW0Tt0lr_2i7bg/view}
TL=$RIFE_DIR/train_log
mkdir -p "$TL"
if [ -f "$TL/flownet.pkl" ] && ls "$TL"/RIFE_HDv3.py >/dev/null 2>&1; then
  echo "already present:"; ls -la "$TL"; exit 0
fi
PY="$VENV/bin/python"
if ! "$PY" -c "import gdown" 2>/dev/null; then
  PIPT=$WORK/software/gdown_pylib; mkdir -p "$PIPT"
  "$PY" -m pip install -q --target "$PIPT" gdown || { echo "gdown install failed" >&2; exit 2; }
  export PYTHONPATH=$PIPT${PYTHONPATH:+:$PYTHONPATH}
fi
TMP=$(mktemp -d "$WORK/tmp_rife.XXXX")
HOME="$TMP" "$PY" -m gdown --no-cookies --fuzzy "$RIFE_URL" -O "$TMP/rife.zip" || { echo "download failed" >&2; exit 3; }
"$PY" - "$TMP/rife.zip" "$TMP/x" <<'PY'
import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])
PY
# the zip may hold train_log/ or the files at top level; copy every .py and .pkl into train_log
find "$TMP/x" -type f \( -name '*.py' -o -name '*.pkl' \) -exec cp {} "$TL/" \;
rm -rf "$TMP"
ls -la "$TL"
[ -f "$TL/flownet.pkl" ] && [ -f "$TL/RIFE_HDv3.py" ] && echo "RIFE ready" || { echo "RIFE files missing after unzip" >&2; exit 4; }
