#!/bin/bash
# One piece of an ArticSync ablation (encoder swap, losses, normalisation), so seeds and evaluations run side by side on separate workers.
# MODE=train ARM=<arm> SEED=<k>: train one seed (GPU).
# MODE=eval ARM=<arm> DS=dev|vb2_b1|zeroshot_6lang: score BiEncoder-1D and ARM, paired CIs ARM vs BiEncoder-1D (CPU).
set -u
export WORK=${WORK:-/scratch/tanmay.mohan.ug24/indicsync_v2}
CODE=$(cd "$(dirname "$0")/.." && pwd)
export TORCH_HOME=$WORK/cache/torch XDG_CACHE_HOME=$WORK/cache/xdg HF_HOME=$WORK/cache/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${OMP_NUM_THREADS:-4}
export PYTHONPATH=$CODE:$CODE/hpc_next
cd "$CODE"
PY="$WORK/envs/indicsync2/bin/python"
t0=$(date +%s)
if [ "$MODE" = "train" ]; then
  "$PY" -u scripts/train.py --work "$WORK" --arms "$ARM" --seeds "$SEED" --steps 2800 2>&1 | grep -v -i warn
  rc=${PIPESTATUS[0]}
  ls -la "$WORK/articsync_v3/checkpoints/${ARM}_s${SEED}.pt"
else
  # ARM may list several arms (comma-separated); NOBASE=1 scores them without BiEncoder-1D (e.g. under ARTICSYNC_NORM).
  RES=$WORK/articsync_v3/results_encoder_swap/${TAG:-$ARM}_${DS}
  EVAL_ARMS="BiEncoder-1D,$ARM"; [ "${NOBASE:-0}" = "1" ] && EVAL_ARMS="$ARM"
  mkdir -p "$RES" "${OUT:-/tmp}"
  if [ "$DS" = "dev" ]; then
    "$PY" -u scripts/evaluate.py --work "$WORK" --phase dev --arms "$EVAL_ARMS" --workers "${WORKERS:-6}" --out "$RES" 2>&1 | grep -v -i warn
  else
    "$PY" -u scripts/evaluate.py --work "$WORK" --phase holdout --arms "$EVAL_ARMS" --flagship BiEncoder-1D --refs "$ARM" \
      --n_boot 1000 --workers "${WORKERS:-6}" --datasets "$DS" --skip_extras --out "$RES" 2>&1 | grep -v -i warn
  fi
  rc=${PIPESTATUS[0]}
  cp "$RES"/*.csv "${OUT:-/tmp}/" 2>/dev/null
fi
echo "PART_DONE mode=$MODE arm=$ARM rc=$rc $(( $(date +%s) - t0 ))s"
exit $rc
