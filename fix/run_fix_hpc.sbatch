#!/bin/bash
# Fix pilot F1-F3 (research/fix/PREREG_FIX.md) on the 577-clip HPC set.
# Step 1 (GPU): SyncNet v2 embeddings from WORK/versions/<uid>/<VERSIONS>.mp4/.wav (224 crops,
#   no face detection, no internet). Step 2 (CPU): cohort Z-norm and baselines -> RESULTS_DIR.
# Memory: SyncNet v2 + batch 64 needs < 3 GB GPU RAM, so a 24 GB rtx slice is enough. The H200
# is refused unless ALLOW_H200=1 is set by the owner.
# Runtime estimate [estimate]: ~2 s per clip-version on a GPU -> 577 x 1 version ~ 20 min.
# Submit: sbatch fix/run_fix_hpc.sbatch     (env overrides below; resumable)
#SBATCH --job-name=syncfix_znorm
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail

if [[ "${SLURM_JOB_PARTITION:-}" == *h200* || "${SLURM_JOB_GRES:-}${SLURM_GPUS:-}" == *h200* ]]; then
  if [[ "${ALLOW_H200:-0}" != "1" ]]; then
    echo "Refusing to run on H200 without ALLOW_H200=1 (this job fits a 24 GB slice)." >&2
    exit 2
  fi
fi

REPO_DIR=${REPO_DIR:-${HPCQ_SCRIPT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}
WORK=${WORK:-/scratch/$USER/indicsync_v2}
VENV=${VENV:-$WORK/envs/indicsync2}
SYNCNET_DIR=${SYNCNET_DIR:-$WORK/software/syncnet_python}
VERSIONS_DIR=${VERSIONS_DIR:-$WORK/versions}
VERSIONS=${VERSIONS:-r100}
OUT=${OUT:-$WORK/fix/feats}
RESULTS_DIR=${RESULTS_DIR:-$WORK/fix/results}
# uid, group/lang, speaker_id; without speakers the bootstrap falls back to clips
MANIFEST=${MANIFEST:-$REPO_DIR/hpc_next/results_hpc/judge_sample.csv}
MP_MODEL=${MP_MODEL:-/none}

# keep caches off the over-quota home
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-$WORK/.cache}
export TORCH_HOME=${TORCH_HOME:-$WORK/.cache/torch}
export MPLCONFIGDIR=${MPLCONFIGDIR:-$WORK/.cache/mpl}
mkdir -p logs "$OUT" "$RESULTS_DIR" "$XDG_CACHE_HOME"

# shellcheck disable=SC1091
source "$VENV/bin/activate"
nvidia-smi -L || true
python - <<'EOF'
import importlib, importlib.util, sys
miss = [m for m in ("torch", "cv2", "scipy", "pandas", "python_speech_features") if importlib.util.find_spec(m) is None]
if miss:
    sys.exit(f"missing python modules (compute nodes have no internet; install on the login node): {miss}")
EOF
test -f "$SYNCNET_DIR/data/syncnet_v2.model" || { echo "no syncnet_v2.model in $SYNCNET_DIR/data" >&2; exit 3; }

cd "$REPO_DIR/fix"
python extract.py --versions_dir "$VERSIONS_DIR" --versions "$VERSIONS" --out "$OUT" \
  --syncnet_dir "$SYNCNET_DIR" --mp_model "$MP_MODEL" --resume ${LIMIT:+--limit $LIMIT}
n_ok=$(python -c "import pandas as pd; d=pd.read_csv('$OUT/extract_log_0.csv'); print(int(d.ok.astype(str).eq('True').sum()))")
echo "valid embedding rows: $n_ok"
[[ "$n_ok" -ge 2 ]] || { echo "too few valid rows" >&2; exit 4; }

if [[ "$VERSIONS" == *,* ]]; then
  echo "Several versions extracted; run analyse.py per version (it scores one version at a time)."
  exit 0
fi
if [[ ! -f "$MANIFEST" ]]; then
  echo "MANIFEST $MANIFEST not found; building one from uids (no speaker ids)." >&2
  MANIFEST=$OUT/manifest_from_dir.csv
  python -c "import pandas as pd; d=pd.read_csv('$OUT/extract_log_0.csv'); pd.DataFrame({'uid': d.uid}).to_csv('$MANIFEST', index=False)"
fi
python analyse.py --feats "$OUT" --manifest "$MANIFEST" --log "$OUT/extract_log_0.csv" --out "$RESULTS_DIR"
echo "done: $RESULTS_DIR/summary.json"
