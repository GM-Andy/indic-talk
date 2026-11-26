#!/bin/bash
# GPU job (H200 or 48 GB slice): cross-dub arm (prereg research/backlog/PREREG_CROSSDUB.md).
# 1 design + inputs (CPU), 2 LatentSync 1.6 generation of the 2x2 face x audio language cells,
# 3 scoring with replication/rep_judges.py (true + swapped audio, 4 judge rows), 4 analysis.
# Needs hpcq/login/crossdub_setup.sh first ($WORK/software/LatentSync_gen/READY).
# GPU memory: LatentSync 1.6 at 512 px ~ 18 GB [estimate]; rep_judges ~ 6 GB. N_PER_LANG=60 gives
# 240 generations, ~40 s each on an H200 [estimate] ~ 3 h. Resumable at every step.
# Smoke: N_PER_LANG=2 (8 generations).
#SBATCH --job-name=crossdub
#SBATCH --partition=rtx
#SBATCH --gres=gpu:2g.48gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --output=slurm-%x-%j.log
set -uo pipefail
REPO_DIR=${REPO_DIR:-${HPCQ_SCRIPT_DIR:-$(cd "$(dirname "$0")" && pwd)}}
export REPO_DIR
CODE=${HPCQ_CODE:-$REPO_DIR/..}
export WORK=${WORK:-/scratch/$USER/indicsync_v2}
VENV=${VENV:-$WORK/envs/indicsync2} GENV=${GENV:-$WORK/envs/latentsync_gen}
export GEN_LS=${GEN_LS:-$WORK/software/LatentSync_gen}
XD=${XD_DIR:-$WORK/crossdub}
RESULTS=${RESULTS:-${HPCQ_OUT:-$REPO_DIR/results}}
N_PER_LANG=${N_PER_LANG:-60} SEED=${SEED:-0}
export HF_HOME=${HF_HOME:-$WORK/cache/huggingface} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-$WORK/cache/xdg} MPLCONFIGDIR=${MPLCONFIGDIR:-$WORK/cache/mpl}
export TORCH_HOME=${TORCH_HOME:-$WORK/cache/torch} PATH=$WORK/bin:$PATH
mkdir -p "$XD" "$RESULTS"
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1); echo "GPU: $GPU_NAME"
case "$GPU_NAME" in *H200*) [ "${ALLOW_H200:-0}" = 1 ] || { echo "Refusing H200 (set ALLOW_H200=1)." >&2; exit 1; } ;; esac
[ -f "$GEN_LS/READY" ] || { echo "run hpcq/login/crossdub_setup.sh first ($GEN_LS/READY missing)" >&2; exit 2; }

echo "== 1 design"
"$VENV/bin/python" "$REPO_DIR/28_crossdub_make.py" "$REPO_DIR/results_hpc/judge_sample.csv" "$CODE/team_per_clip_hpc.csv" \
   "$WORK/versions" "${CLIPS:-$WORK/clips}" "$XD" "$N_PER_LANG" "$SEED" || exit 3
cp "$XD/design.csv" "$RESULTS/crossdub_design.csv"
echo "== 2 generate"
"$GENV/bin/python" "$REPO_DIR/28_crossdub_gen.py" "$XD" "${SHARD:-0/1}" || exit 4
cat "$XD"/gen_log_*.csv > "$RESULTS/crossdub_gen_log.csv" 2>/dev/null
echo "== 3 score"
"$VENV/bin/python" - "$XD" <<'PY'
import sys, pandas as pd
d = pd.read_csv(f"{sys.argv[1]}/design.csv")
s = pd.DataFrame(dict(uid=d.uid, lang=d.cell, tier=1, n_target=9999, youtube_id=d.youtube_id))
s["rank"] = s.groupby("lang").cumcount()
s.to_csv(f"{sys.argv[1]}/rep_sample.csv", index=False)
PY
(SAMPLE_IN=$XD/rep_sample.csv CLIPS=$XD/gen OUT_NAME=judges_crossdub VENV=$VENV HPCQ_OUT=$XD/score \
   bash "$REPO_DIR/20_rep_judges.sbatch") || exit 5
cp "$XD/score/judges_crossdub.csv" "$RESULTS/"
echo "== 4 analysis"
"$VENV/bin/python" "$REPO_DIR/28b_crossdub_analyse.py" "$RESULTS/judges_crossdub.csv" "$XD/design.csv" "$RESULTS" ${BOOT:-2000}
