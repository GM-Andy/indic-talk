#!/bin/bash
# Synchformer window-length sweep (prereg: hpc_next/PREREG_WINDOW.md). RTX 24 GB slice only.
# One feature pass per clip x audio condition (6), then 5 window lengths x tiles on the transformer.
# Estimate [estimate]: ~2 s per clip on the slice, 577 clips ~ 20 min; peak GPU memory well under 24 GB.
# Smoke first (3 clips per language, counts valid rows):
#   SMOKE=3 sbatch --export=ALL 17_synch_window.sbatch
# Full run:
#   sbatch --export=ALL 17_synch_window.sbatch                 # full-frame clips (primary)
#   INPUT=r1null sbatch --export=ALL 17_synch_window.sbatch    # 08 crops (secondary)
#SBATCH --job-name=indicsync_synchwin
#SBATCH --account=general
#SBATCH --qos=general
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
export PATH="${FFMPEG_BIN:-/scratch/tanmay.mohan.ug24/indicsync_v2/bin}:$PATH"   # static ffmpeg lives here; compute nodes have none
set -euo pipefail
REPO_DIR=${HPCQ_SCRIPT_DIR:-$(cd "$(dirname "$0")" && pwd)}; export REPO_DIR
export WORK=${WORK:-/scratch/tanmay.mohan.ug24/indicsync_v2}
export CLIPS=${CLIPS:-$WORK/clips}
export SY_DIR=${SY_DIR:-$WORK/software/Synchformer}
export SY_CKPT=${SY_CKPT:-23-12-23T18-33-57}
export RESULTS=${RESULTS:-$REPO_DIR/results}
export CLIP_TABLE=${CLIP_TABLE:-$REPO_DIR/../team_per_clip.csv}
VENV=${VENV:-$WORK/envs/indicsync2}
mkdir -p logs "$RESULTS"
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1); echo "GPU: $GPU_NAME"
case "$GPU_NAME" in *H200*) [ "${ALLOW_H200:-0}" = 1 ] || { echo "Refusing H200 (set ALLOW_H200=1)." >&2; exit 1; } ;; esac
source "$VENV/bin/activate"
python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__)"
srun python "$REPO_DIR/17_synch_window.py"
python - <<'PY'
import os, pandas as pd, pathlib
r = pathlib.Path(os.environ["RESULTS"])
f = sorted(r.glob("synch_window*.csv"), key=lambda p: p.stat().st_mtime)[-1]
d = pd.read_csv(f)
ok = d[d.error.isna() & d.p_true.notna()]
print(f, "valid rows:", len(ok), "clips:", ok.uid.nunique(), "errors:", d.error.notna().sum())
print(ok.groupby(["group", "S"]).uid.nunique().unstack())
PY
nvidia-smi --query-gpu=memory.used --format=csv
