#!/bin/bash
#SBATCH --job-name=fs_train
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
mkdir -p "$RESULTS" "$WORK/factorsync/tmp" "$WORK/factorsync/tmp/torch" "$WORK/factorsync/tmp/hf" "$WORK/factorsync/eval_csvs" "$WORK/factorsync/runs"
export TMPDIR="$WORK/factorsync/tmp"
export TORCH_HOME="$WORK/factorsync/tmp/torch"
export HF_HOME="$WORK/factorsync/tmp/hf"

ARCH="${ARCH:?}"
LANGS="${LANGS:?}"
SEED="${SEED:?}"
JNAME="${JNAME:?}"
STEPS="${STEPS:-2000}"
# Addendum A1: LR_BACKBONE=0 freezes the SyncNet backbone (AdamW with lr 0 makes no update); NO_AUG=1 turns off augmentation.

RUN_DIR="$WORK/factorsync/runs/${JNAME}"
mkdir -p "$RUN_DIR"
cd "$CODE"

MANIFEST_MT="$WORK/factorsync/manifests/train_mt.csv"
MANIFEST_TV="$WORK/factorsync/manifests/eval_talkvid.csv"
MANIFEST_VB="$WORK/factorsync/manifests/eval_vb2_dev.csv"

echo "=== TRAIN $JNAME (arch=$ARCH langs=$LANGS seed=$SEED steps=$STEPS) ==="
python -m factorsync.train --arch "$ARCH" --langs "$LANGS" --seed "$SEED" \
  --manifest "$MANIFEST_MT" --out "$RUN_DIR" \
  --steps "$STEPS" --bs 16 --L 20 --val_every 200 --workers 4 \
  --lr_backbone "${LR_BACKBONE:-1e-5}" ${NO_AUG:+--no_aug}

cp "$RUN_DIR/train_log.csv" "$RESULTS/${JNAME}_train_log.csv"

echo "=== EVAL TALKVID ($JNAME) ==="
python -m factorsync.eval_harness --dataset talkvid --manifest "$MANIFEST_TV" \
  --conds v_null,v_fps8,v_crf34,v_crf40,v_occ75,v_occfh50 \
  --judge_kind "$ARCH" --judge_name "$JNAME" --ckpt "$RUN_DIR/best.pt" \
  --out "$WORK/factorsync/eval_csvs/${JNAME}_talkvid.csv"

echo "=== EVAL VB2_DEV ($JNAME) ==="
python -m factorsync.eval_harness --dataset vb2_dev --manifest "$MANIFEST_VB" \
  --conds v_null,v_fps8,v_crf34,v_occ75,v_occfh50 \
  --judge_kind "$ARCH" --judge_name "$JNAME" --ckpt "$RUN_DIR/best.pt" \
  --out "$WORK/factorsync/eval_csvs/${JNAME}_vb2.csv"

echo "=== QUICK SUMMARY IN OUT ==="
mkdir -p "$RUN_DIR/tmp_eval"
cp "$WORK/factorsync/eval_csvs/${JNAME}_talkvid.csv" "$WORK/factorsync/eval_csvs/${JNAME}_vb2.csv" "$RUN_DIR/tmp_eval/"
python -m factorsync.analyse --results_dir "$RUN_DIR/tmp_eval" --out "$RESULTS" --n_boot 200
rm -rf "$RUN_DIR/tmp_eval"
echo "DONE_$JNAME"
