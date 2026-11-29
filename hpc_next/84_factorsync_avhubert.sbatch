#!/bin/bash
# AV-HuBERT (English, base_lrs3_iter5, meta mouth ROI) through factorsync/eval_harness.py: same dose versions,
# 20 swap donors and +-3/+-5 hard shifts as the SyncNet, FactorSync and Synchformer baselines (82_*.sbatch).
# Env: DATASET talkvid|vb2_dev|both (default both); LIMIT clips per language (smoke); CONDS override;
#      ANALYSE=1 runs factorsync.analyse on the AV-HuBERT csvs afterwards. Output csvs also go to
#      WORK/factorsync/eval_csvs/avh_base_en_<dataset>.csv next to the other judges.
#SBATCH --job-name=fs_avh
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=06:00:00
set -euo pipefail
export WORK="${WORK:-/scratch/$USER/indicsync_v2}"
export PATH="$WORK/bin:$PATH"
VENV="${VENV:-$WORK/envs/indicsync2}"
source "$VENV/bin/activate"
CODE="${HPCQ_CODE:-$(cd "$(dirname "$0")/.." && pwd)}"
RESULTS="${RESULTS:-$WORK/factorsync/out}"
JW=${JW:-$WORK/software/judges}
export PYTHONPATH=$JW/pylib${PYTHONPATH:+:$PYTHONPATH}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MPLCONFIGDIR=$WORK/cache/mpl XDG_CACHE_HOME=$WORK/cache
export MP_TASK=${MP_TASK:-$WORK/software/face_landmarker.task}
export TMPDIR="$WORK/factorsync/tmp" OMP_NUM_THREADS=4
mkdir -p "$RESULTS" "$TMPDIR" "$WORK/factorsync/eval_csvs" "$MPLCONFIGDIR"
cd "$CODE"
HF=${AVH_HF:-$JW/hf/base_lrs3_iter5}
LIM=${LIMIT:-0}
TAG=${LIMIT:+_smoke}
run() {  # dataset manifest conds
  local out="$RESULTS/avh_base_en_$1${TAG}.csv"
  python -m factorsync.eval_harness --dataset "$1" --manifest "$2" --conds "${CONDS:-$3}" --judge_kind avhubert \
    --judge_name avh_base_en --ckpt "$HF" --limit "$LIM" --out "$out"
  [ -z "$TAG" ] && cp "$out" "$WORK/factorsync/eval_csvs/avh_base_en_$1.csv"
  python - "$out" <<'PY'
import sys, pandas as pd
d = pd.read_csv(sys.argv[1]); p = d[d.pair == "pos"]
print("rows", len(d), "clips per cond", p.groupby("cond").uid.nunique().to_dict())
print("median conf_local pos / swap / shift5:", round(p.conf_local.median(), 4), round(d[d.pair == "swap"].conf_local.median(), 4),
      round(d[d.pair.isin(["shift_5", "shift_-5"])].conf_local.median(), 4))
print("pos pred_offset share |off|<=1:", round((p.pred_offset.abs() <= 1).mean(), 3))
PY
}
DS=${DATASET:-both}
case "$DS" in talkvid|both) run talkvid "$WORK/factorsync/manifests/eval_talkvid.csv" v_null,v_fps8,v_crf34,v_crf40,v_occ75,v_occfh50 ;; esac
case "$DS" in vb2_dev|both) run vb2_dev "$WORK/factorsync/manifests/eval_vb2_dev.csv" v_null,v_fps8,v_crf34,v_occ75,v_occfh50 ;; esac
if [ "${ANALYSE:-0}" = 1 ]; then
  T="$RESULTS/tmp_eval"; mkdir -p "$T"
  cp "$WORK"/factorsync/eval_csvs/avh_base_en_*.csv "$T/"
  python -m factorsync.analyse --results_dir "$T" --out "$RESULTS" --n_boot 200
  rm -rf "$T"
fi
echo DONE_AVH
