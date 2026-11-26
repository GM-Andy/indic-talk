#!/bin/bash
# Run the Python body of 17_viseme_windows.sbatch outside Slurm (Kaggle or local).
# Needs: PY (venv python), REPO_DIR, WORK, RESULTS, SYNCNET_PY_DIR, MP_TASK; optional DEVICE, N_CLIPS, VERSION.
set -euo pipefail
export VERSION=${VERSION:-r100} N_CLIPS=${N_CLIPS:-0} WHISPER_MODEL=${WHISPER_MODEL:-large-v3}
export PYTHONPATH="$SYNCNET_PY_DIR:$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"
sed -n "/^python - <<'PY'$/,/^PY$/p" "$REPO_DIR/17_viseme_windows.sbatch" | sed '1d;$d' > "$WORK/run17.py"
"$PY" "$WORK/run17.py"
