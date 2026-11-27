#!/bin/bash
# Login node (has internet): pyworld (WORLD vocoder) for the stream-perturbation arm, installed
# with --target into $WORK/software/streams_pylib so the shared venv stays untouched.
# 24_streams.sbatch adds that dir to PYTHONPATH. Also checks librosa and ffmpeg. Idempotent.
set -uo pipefail
WORK=${WORK:-/scratch/tanmay.mohan.ug24/indicsync_v2}
PY=${PY:-$WORK/envs/indicsync2/bin/python}
T=$WORK/software/streams_pylib; mkdir -p "$T" "$WORK/cache/pip"
export PIP_CACHE_DIR=$WORK/cache/pip PATH=$WORK/bin:$PATH
command -v uv >/dev/null || export PATH=$WORK/bin:$HOME/.local/bin:$PATH
export UV_CACHE_DIR=$WORK/cache/uv
if "$PY" -c "import pyworld" 2>/dev/null; then echo "pyworld already in the venv"
elif "$PY" -m pip --version >/dev/null 2>&1; then "$PY" -m pip install -q --no-deps --target "$T" pyworld || exit 1
else uv pip install -q --python "$PY" --no-deps --target "$T" pyworld || exit 1   # venv has no pip
fi
PYTHONPATH=$T "$PY" - <<'PY' || exit 1
import numpy as np, pyworld, librosa, scipy
x = np.sin(2 * np.pi * 150 * np.arange(16000) / 16000)
f0, t = pyworld.harvest(x, 16000)
print("pyworld", pyworld.__version__, "f0 median", float(np.median(f0[f0 > 0])), "librosa", librosa.__version__)
PY
command -v ffmpeg && ffmpeg -version | head -1
date > "$T/READY"; echo READY
