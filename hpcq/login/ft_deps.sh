#!/bin/bash
# Login node (internet): add the packages LatentSync's train_syncnet needs to the indicsync2 venv, then
# import-check the training module so every missing package shows up in one go. Output: tail of the log only.
set -uo pipefail
WORK=${WORK:-/scratch/tanmay.mohan.ug24/indicsync_v2}
V=$WORK/envs/indicsync2; UV=$WORK/bin/uv
export UV_CACHE_DIR=$WORK/cache/uv TMPDIR=$WORK/cache/tmp; mkdir -p "$TMPDIR"
"$UV" pip install --python "$V/bin/python" accelerate 2>&1 | tail -4
cd "$WORK/software/LatentSync" || exit 3
for i in 1 2 3 4 5 6; do
  m=$(LD_PRELOAD=$WORK/mfa_env/lib/libstdc++.so.6 "$V/bin/python" -c "import scripts.train_syncnet" 2>&1 | grep -o "No module named '[^']*'" | head -1 | sed "s/No module named '\([^'.]*\).*/\1/")
  [ -z "$m" ] && break
  echo "missing: $m"; "$UV" pip install --python "$V/bin/python" "$m" 2>&1 | tail -2
done
LD_PRELOAD=$WORK/mfa_env/lib/libstdc++.so.6 "$V/bin/python" -c "import scripts.train_syncnet; print('train_syncnet imports OK')" 2>&1 | tail -3
