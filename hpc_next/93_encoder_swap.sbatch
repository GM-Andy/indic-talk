#!/bin/bash
# Which lip encoder carries ArticSync's result: train the dot-product model with MultiVSR only and with
# VTP only (3 seeds each), then score them next to BiEncoder-1D on dev and on the held-out sets.
# Env: OUT (copy of result CSVs), STEPS (default 2800), N_BOOT (default 1000).
set -u
export WORK=${WORK:-/scratch/tanmay.mohan.ug24/indicsync_v2}
CODE=$(cd "$(dirname "$0")/.." && pwd)
export TORCH_HOME=$WORK/cache/torch XDG_CACHE_HOME=$WORK/cache/xdg HF_HOME=$WORK/cache/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${OMP_NUM_THREADS:-8}
export PYTHONPATH=$CODE:$CODE/hpc_next
cd "$CODE"
PY="$WORK/envs/indicsync2/bin/python"
ARMS="BiEncoder-1D,BiEncoder-1D-NoVTP,BiEncoder-1D-VTPOnly"
RES=$WORK/articsync_v3/results_encoder_swap
mkdir -p "$RES/dev" "$RES/holdout" "${OUT:-/tmp}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
t0=$(date +%s)
"$PY" -u scripts/train.py --work "$WORK" --arms "BiEncoder-1D-NoVTP,BiEncoder-1D-VTPOnly" --seeds 0,1,2 --steps "${STEPS:-2800}" 2>&1 | grep -v -i warn || exit 1
echo "TRAIN_DONE $(( $(date +%s) - t0 ))s"
"$PY" -u scripts/evaluate.py --work "$WORK" --phase dev --arms "$ARMS" --workers 1 --out "$RES/dev" 2>&1 | grep -v -i warn
cp "$RES/dev"/*.csv "${OUT:-/tmp}/" 2>/dev/null
echo "DEV_DONE $(( $(date +%s) - t0 ))s"
"$PY" -u scripts/evaluate.py --work "$WORK" --phase holdout --arms "$ARMS" --flagship BiEncoder-1D \
  --n_boot "${N_BOOT:-1000}" --workers 1 --datasets vb2_b1,zeroshot_6lang --skip_extras --out "$RES/holdout" 2>&1 | grep -v -i warn
rc=${PIPESTATUS[0]}
cp "$RES/holdout"/*.csv "${OUT:-/tmp}/" 2>/dev/null
echo "HOLDOUT_DONE rc=$rc $(( $(date +%s) - t0 ))s"
exit $rc
