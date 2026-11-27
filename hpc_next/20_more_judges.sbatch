#!/bin/bash
# Extra lip-sync judges (prereg: hpc_next/PREREG_JUDGES.md). Any rtx slice (pass --gres gpu:1);
# H200 only with ALLOW_H200=1 (use 20_more_judges_h200.sbatch, which sets the account).
# NSHARDS=n runs n scoring processes side by side on the one GPU (the work is mostly CPU:
# decode and landmarks), then merges them into judges_extra.csv. Results do not depend on n.
# Weights: run hpcq/login/judges_setup.sh on the login node first (compute nodes are offline).
# Estimate [estimate]: ~20 s per clip on CPU for 5 base judges in the cloud test, GPU much less;
#   604 clips x 4 versions ~ 2 to 3 h on one slice. Resumable: resubmit to continue.
# Smoke: N_CLIPS=3 (3 clips per language). Valid rows per judge are counted at the end.
#SBATCH --job-name=indicsync_judges_extra
#SBATCH --account=general
#SBATCH --qos=general
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
export PATH="${FFMPEG_BIN:-/scratch/tanmay.mohan.ug24/indicsync_v2/bin}:$PATH"   # static ffmpeg lives here; compute nodes have none
set -euo pipefail
REPO_DIR=${REPO_DIR:-${HPCQ_SCRIPT_DIR:-$(cd "$(dirname "$0")" && pwd)}}; export REPO_DIR
export WORK=${WORK:-/scratch/$USER/indicsync_v2}
export VERSIONS_DIR=${VERSIONS_DIR:-$WORK/versions}
export JW=${JW:-$WORK/software/judges}
export SY_DIR=${SY_DIR:-$WORK/software/Synchformer}
export RESULTS=${RESULTS:-${HPCQ_OUT:-$REPO_DIR/results}}
export MPLCONFIGDIR=$WORK/cache/mpl HF_HOME=$WORK/cache/huggingface XDG_CACHE_HOME=$WORK/cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH=$JW/pylib${PYTHONPATH:+:$PYTHONPATH}
VENV=${VENV:-$WORK/envs/indicsync2}
mkdir -p logs "$RESULTS" "$MPLCONFIGDIR"
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1); echo "GPU: $GPU_NAME"
case "$GPU_NAME" in *H200*) [ "${ALLOW_H200:-0}" = 1 ] || { echo "Refusing H200 (set ALLOW_H200=1)." >&2; exit 1; } ;; esac
source "$VENV/bin/activate"
python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__)"
(while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader; sleep 60; done) \
    > "$RESULTS/gpumem_extra_${SLURM_JOB_ID:-local}.log" 2>&1 &
NSHARDS=${NSHARDS:-1}
if [ "$NSHARDS" -le 1 ]; then
  python "$REPO_DIR/20_more_judges.py"
else
  pids=()
  for i in $(seq 0 $((NSHARDS - 1))); do
    SHARD=$i/$NSHARDS OUT_NAME=judges_extra_s$i OMP_NUM_THREADS=2 \
      python "$REPO_DIR/20_more_judges.py" > "$RESULTS/shard_$i.log" 2>&1 & pids+=($!)
  done
  rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
  for i in $(seq 0 $((NSHARDS - 1))); do echo "== shard $i"; tail -n 3 "$RESULTS/shard_$i.log"; done
  python - <<'PY'
import os, glob, pandas as pd
r = os.environ["RESULTS"]
parts = [pd.read_csv(f, dtype=str) for f in sorted(glob.glob(f"{r}/judges_extra_s*.csv"))]
pd.concat(parts).to_csv(f"{r}/judges_extra.csv", index=False)
PY
  [ $rc = 0 ] || echo "WARNING: a shard failed; see shard_*.log"
fi
python - <<'PY'
import os, pandas as pd, pathlib
R = pathlib.Path(os.environ["RESULTS"]); p = R / "judges_extra.csv"
p = p if p.exists() else sorted(R.glob("judges_extra*.csv"))[0]     # _multitalk tag
d = pd.read_csv(p)
ok = d[d.error.isna() & d.score.notna()]
print("valid rows:", len(ok), "of", len(d))
print(ok.assign(lang=ok.uid.str[:2]).groupby(["judge", "lang"]).uid.nunique().unstack())
print(d[d.error.notna()].groupby(["judge", "error"]).size().head(20))
PY
