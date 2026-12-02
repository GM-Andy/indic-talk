#!/bin/bash
# One piece of the encoder-controlled comparison (research/PREREG_ENCODER_DESIGN.md), run by backlog workers.
# MODE=extract SHARD=i/k [SETS=..] [LIMIT=n]: English speech features (GPU).
# MODE=train ARM=<arm> SEED=<k>: one ArticSync-head seed (scripts/train.py, GPU).
# MODE=sftrain ARM=<SF arm> SEED=<k> [LR=..] [TAG=..] [STEPS=..]: one Synchformer-head seed (GPU).
# MODE=eval ARMS=a,b,.. DS=dev|vb2_b1|zeroshot_6lang [FLAG=arm] [REFS=a,b] [RES=name]: score arms, paired CIs (GPU).
set -u
export WORK=${WORK:-/scratch/tanmay.mohan.ug24/indicsync_v2}
CODE=$(cd "$(dirname "$0")/.." && pwd)
export TORCH_HOME=$WORK/cache/torch XDG_CACHE_HOME=$WORK/cache/xdg HF_HOME=$WORK/cache/huggingface MPLCONFIGDIR=$WORK/cache/mpl
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${OMP_NUM_THREADS:-4}
export PYTHONPATH=$CODE:$CODE/hpc_next
cd "$CODE"
PY="$WORK/envs/indicsync2/bin/python"
OUT=${OUT:-/tmp}; mkdir -p "$OUT"
t0=$(date +%s)
case "$MODE" in
  extract)
    "$PY" -u scripts/extract_speech.py --work "$WORK" --shard "$SHARD" --sets "${SETS:-vb2_train_a,mt,talkvid,vb2_dev,vb2_b1,zeroshot_6lang}" \
      --limit "${LIMIT:-0}" 2>&1 | grep -v -i warn | tee "$OUT/extract.log"; rc=${PIPESTATUS[0]} ;;
  train)
    "$PY" -u scripts/train.py --work "$WORK" --arms "$ARM" --seeds "$SEED" --steps "${STEPS:-2800}" 2>&1 | grep -v -i warn | tee "$OUT/train.log"; rc=${PIPESTATUS[0]} ;;
  sftrain)
    "$PY" -u scripts/train_sfhead.py --work "$WORK" --arm "$ARM" --seeds "$SEED" --lr "${LR:-1.5e-4}" --tag "${TAG:-}" \
      --steps "${STEPS:-6000}" 2>&1 | grep -v -i warn | tee "$OUT/train.log"; rc=${PIPESTATUS[0]} ;;
  eval)
    RES=$WORK/articsync_v3/results_encdesign/${RES:-eval}_${DS}; mkdir -p "$RES"
    if [ "$DS" = "dev" ]; then
      "$PY" -u scripts/evaluate.py --work "$WORK" --phase dev --arms "$ARMS" --workers 1 --save_clip_scores --out "$RES" 2>&1 | grep -v -i warn
    else
      "$PY" -u scripts/evaluate.py --work "$WORK" --phase holdout --arms "$ARMS" --flagship "${FLAG:-BiEncoder-1D}" --refs "${REFS:-}" \
        --n_boot "${N_BOOT:-1000}" --workers 1 --datasets "$DS" --skip_extras --save_clip_scores --out "$RES" 2>&1 | grep -v -i warn
    fi
    rc=${PIPESTATUS[0]}; cp "$RES"/*.csv "$OUT/" 2>/dev/null ;;
  *) echo "unknown MODE $MODE"; rc=2 ;;
esac
echo "PART_DONE mode=$MODE rc=$rc $(( $(date +%s) - t0 ))s"
exit $rc
