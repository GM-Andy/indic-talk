#!/bin/bash
#SBATCH --job-name=fs_base
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=02:00:00
set -euo pipefail

export WORK="${WORK:-/scratch/$USER/indicsync_v2}"
export PATH="$WORK/bin:$PATH"
VENV="${VENV:-$WORK/envs/indicsync2}"
source "$VENV/bin/activate"
CODE="${HPCQ_CODE:-$(cd "$(dirname "$0")/.." && pwd)}"
RESULTS="${RESULTS:-$WORK/factorsync/out}"
mkdir -p "$RESULTS" "$WORK/factorsync/tmp" "$WORK/factorsync/tmp/torch" "$WORK/factorsync/tmp/hf" "$WORK/factorsync/eval_csvs"
export TMPDIR="$WORK/factorsync/tmp"
export TORCH_HOME="$WORK/factorsync/tmp/torch"
export HF_HOME="$WORK/factorsync/tmp/hf"

JKIND="${JKIND:?}"
cd "$CODE"
MANIFEST_TV="$WORK/factorsync/manifests/eval_talkvid.csv"
MANIFEST_VB="$WORK/factorsync/manifests/eval_vb2_dev.csv"

echo "=== BASELINE EVAL $JKIND ==="
python -m factorsync.eval_harness --dataset talkvid --manifest "$MANIFEST_TV" \
  --conds v_null,v_fps8,v_crf34,v_crf40,v_occ75,v_occfh50 \
  --judge_kind "$JKIND" --out "$WORK/factorsync/eval_csvs/${JKIND}_talkvid.csv"

python -m factorsync.eval_harness --dataset vb2_dev --manifest "$MANIFEST_VB" \
  --conds v_null,v_fps8,v_crf34,v_occ75,v_occfh50 \
  --judge_kind "$JKIND" --out "$WORK/factorsync/eval_csvs/${JKIND}_vb2.csv"

mkdir -p "$RESULTS/tmp_eval"
cp "$WORK/factorsync/eval_csvs/${JKIND}_talkvid.csv" "$WORK/factorsync/eval_csvs/${JKIND}_vb2.csv" "$RESULTS/tmp_eval/"
python -m factorsync.analyse --results_dir "$RESULTS/tmp_eval" --out "$RESULTS" --n_boot 200
rm -rf "$RESULTS/tmp_eval"
echo "DONE_BASE_$JKIND"
