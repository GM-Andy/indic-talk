#!/bin/bash
#SBATCH --job-name=fs_eval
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
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4

DATASET="${DATASET:?}"
MANIFEST="${MANIFEST:?}"
CONDS="${CONDS:?}"
ARCH="${ARCH:?}"
JNAME="${JNAME:-$ARCH}"
CKPT="${CKPT:-}"
OUT_CSV="${OUT_CSV:?}"

cd "$CODE"
echo "=== EVAL_ONLY $JNAME dataset=$DATASET conds=$CONDS ==="
if [ -n "$CKPT" ]; then
  python -m factorsync.eval_harness --dataset "$DATASET" --manifest "$MANIFEST" \
    --conds "$CONDS" --judge_kind "$ARCH" --judge_name "$JNAME" --ckpt "$CKPT" --out "$OUT_CSV"
else
  python -m factorsync.eval_harness --dataset "$DATASET" --manifest "$MANIFEST" \
    --conds "$CONDS" --judge_kind "$ARCH" --judge_name "$JNAME" --out "$OUT_CSV"
fi
echo "DONE_EVAL_$JNAME"
