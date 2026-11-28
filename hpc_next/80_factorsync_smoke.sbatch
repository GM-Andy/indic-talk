#!/bin/bash
#SBATCH --job-name=fs_smoke
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=00:30:00
set -euo pipefail

export WORK="${WORK:-/scratch/$USER/indicsync_v2}"
export PATH="$WORK/bin:$PATH"
VENV="${VENV:-$WORK/envs/indicsync2}"
source "$VENV/bin/activate"
CODE="${HPCQ_CODE:-$(cd "$(dirname "$0")/.." && pwd)}"
RESULTS="${RESULTS:-$WORK/factorsync/smoke_out}"
mkdir -p "$RESULTS" "$WORK/factorsync/tmp" "$WORK/factorsync/tmp/torch" "$WORK/factorsync/tmp/hf"
export TMPDIR="$WORK/factorsync/tmp"
export TORCH_HOME="$WORK/factorsync/tmp/torch"
export HF_HOME="$WORK/factorsync/tmp/hf"

cd "$CODE"
MANIFEST_MT="$WORK/factorsync/manifests/train_mt.csv"
MANIFEST_TV="$WORK/factorsync/manifests/eval_talkvid.csv"
MANIFEST_VB="$WORK/factorsync/manifests/eval_vb2_dev.csv"

echo "=== 1. Smoke train factorsync (15 steps, 32 clips) ==="
python -m factorsync.train --arch factorsync --langs en --seed 0 \
  --manifest "$MANIFEST_MT" --out "$RESULTS/tr_fs" \
  --steps 15 --bs 8 --L 20 --val_every 15 --max_train 40 --max_val 16 --workers 2

echo "=== 2. Smoke train syncnet_ft (15 steps, 32 clips) ==="
python -m factorsync.train --arch syncnet_ft --langs en --seed 0 \
  --manifest "$MANIFEST_MT" --out "$RESULTS/tr_sn" \
  --steps 15 --bs 8 --L 20 --val_every 15 --max_train 40 --max_val 16 --workers 2

echo "=== 3. Smoke eval stock_syncnet + canary + factorsync + synchformer_lrs3 ==="
python -m factorsync.eval_harness --dataset talkvid --manifest "$MANIFEST_TV" \
  --conds v_null,v_fps8 --judge_kind stock_syncnet --limit 3 --out "$RESULTS/ev_stock_tv.csv"
python -m factorsync.eval_harness --dataset talkvid --manifest "$MANIFEST_TV" \
  --conds v_null,v_fps8 --judge_kind factorsync --judge_name fs_en_s0 \
  --ckpt "$RESULTS/tr_fs/best.pt" --limit 3 --out "$RESULTS/ev_fs_tv.csv"
python -m factorsync.eval_harness --dataset vb2_dev --manifest "$MANIFEST_VB" \
  --conds v_null,v_fps8 --judge_kind synchformer_lrs3 --limit 2 --out "$RESULTS/ev_synch_vb.csv"

echo "=== 4. Smoke analysis + permuted dry run ==="
mkdir -p "$RESULTS/csvs"
cp "$RESULTS"/ev_*.csv "$RESULTS/csvs/"
python -m factorsync.analyse --results_dir "$RESULTS/csvs" --out "$RESULTS/ana" --n_boot 30
python -m factorsync.analyse --results_dir "$RESULTS/csvs" --out "$RESULTS/ana" --n_boot 30 --permute_labels
echo "SMOKE_ALL_OK"
