#!/bin/bash
# One piece of the encoder-controlled comparison (research/PREREG_ENCODER_DESIGN.md), run by backlog workers.
# MODE=extract SHARD=i/k [SETS=..] [LIMIT=n]: English speech features (GPU).
# MODE=train ARM=<arm> SEED=<k>: one ArticSync-head seed (scripts/train.py, GPU).
# MODE=sftrain ARM=<SF arm> SEED=<k> [LR=..] [TAG=..] [STEPS=..]: one Synchformer-head seed (GPU).
# MODE=winext ENC=ml|sf_as|sf_lrs3 SHARD=i/k [SETS=..] [LIMIT=n]: leak-free window features (GPU).
# MODE=sfext TAG=sf_lrs3|sf_as SHARD=i/k [LIMIT=n] [SETS=..]: Synchformer's own encoder features (GPU).
# MODE=bilman: build test_bilingual_a.csv (CPU). MODE=feat FMODE=<extract_features mode> CONDS=..: lip + MMS features (GPU).
# MODE=base DSET=<dataset> JUDGE=<judge> CONDS=..: a published judge on a dataset (scripts/eval_baselines.py, GPU).
# MODE=shiftext SHARD=i/k: MMS features of shifted training audio, encoded after the shift (GPU).
# MODE=sfsel ARM=<SF/SN arm> LRS=a,b,c [SEEDS=k]: pick the lr by Split-A validation loss, train more seeds (scripts/select_lr.py).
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
      --limit "${LIMIT:-0}" 2>&1 | grep --line-buffered -v -i warn | tee "$OUT/extract.log"; rc=${PIPESTATUS[0]} ;;
  train)
    "$PY" -u scripts/train.py --work "$WORK" --arms "$ARM" --seeds "$SEED" --steps "${STEPS:-2800}" 2>&1 | grep --line-buffered -v -i warn | tee "$OUT/train.log"; rc=${PIPESTATUS[0]} ;;
  sftrain)
    "$PY" -u scripts/train_sfhead.py --work "$WORK" --arm "$ARM" --seeds "$SEED" --lr "${LR:-1.5e-4}" --tag="${TAG:-}" \
      --steps "${STEPS:-6000}" 2>&1 | grep --line-buffered -v -i warn | tee "$OUT/train.log"; rc=${PIPESTATUS[0]} ;;
  shiftext)
    "$PY" -u scripts/extract_shifted_train.py --work "$WORK" --shard "$SHARD" --limit "${LIMIT:-0}" 2>&1 | grep --line-buffered -v -i warn | tee "$OUT/shiftext.log"; rc=${PIPESTATUS[0]} ;;
  rmws)  # set aside checkpoints before retraining them (PREFIX=<name start>, default *-WS*; EXCLUDE=<substring kept>;
         # OLD=<subfolder>; empty: delete). PREFIX and EXCLUDE carry no glob chars (worker env rule).
    C=$WORK/articsync_v3/checkpoints; PAT=${PREFIX:+${PREFIX}*}; PAT=${PAT:-*-WS*}
    [ -n "${OLD:-}" ] && mkdir -p "$C/$OLD"
    for f in "$C"/$PAT; do
      [ -f "$f" ] || continue
      [ -n "${EXCLUDE:-}" ] && case $(basename "$f") in *"$EXCLUDE"*) continue ;; esac
      echo "$f" | tee -a "$OUT/removed.txt"
      if [ -n "${OLD:-}" ]; then mv "$f" "$C/$OLD/"; else rm -f "$f"; fi
    done; rc=0 ;;
  sfsel)
    "$PY" -u scripts/select_lr.py --work "$WORK" --arm "$ARM" --lrs "$LRS" --seeds "${SEEDS:-}" --steps "${STEPS:-6000}" ${REDO:+--redo} 2>&1 | grep --line-buffered -v -i warn | tee "$OUT/sfsel.log"; rc=${PIPESTATUS[0]} ;;
  eval)
    RES=$WORK/articsync_v3/results_encdesign/${RES:-eval}_${DS}; mkdir -p "$RES"
    if [ "$DS" = "dev" ]; then
      "$PY" -u scripts/evaluate.py --work "$WORK" --phase dev --arms "$ARMS" --workers "${WORKERS:-1}" ${CONDS:+--conds "$CONDS"} --save_clip_scores --out "$RES" 2>&1 | grep --line-buffered -v -i warn
    else
      "$PY" -u scripts/evaluate.py --work "$WORK" --phase holdout --arms "$ARMS" --flagship "${FLAG:-BiEncoder-1D}" --refs "${REFS:-}" \
        --n_boot "${N_BOOT:-1000}" --workers "${WORKERS:-1}" ${CONDS:+--conds "$CONDS"} --datasets "$DS" --skip_extras --save_clip_scores --out "$RES" 2>&1 | grep --line-buffered -v -i warn
    fi
    rc=${PIPESTATUS[0]}; cp "$RES"/*.csv "$OUT/" 2>/dev/null ;;
  winext)
    "$PY" -u scripts/extract_window_feats.py --work "$WORK" --enc "$ENC" --shard "${SHARD:-0/1}" --limit "${LIMIT:-0}"       ${SETS:+--sets "$SETS"} 2>&1 | grep --line-buffered -v -i warn | tee "$OUT/winext.log"; rc=${PIPESTATUS[0]} ;;
  sfext)
    "$PY" -u scripts/extract_synchformer_feats.py --work "$WORK" --tag "$TAG" --shard "$SHARD" --limit "${LIMIT:-0}" \
      ${SETS:+--sets "$SETS"} 2>&1 | grep --line-buffered -v -i warn | tee "$OUT/sfext.log"; rc=${PIPESTATUS[0]} ;;
  bilman)
    "$PY" -u scripts/build_bilingual_a.py --work "$WORK" 2>&1 | tee "$OUT/bilman.log"; rc=${PIPESTATUS[0]}
    cp "$WORK/articsync_v3/manifests/test_bilingual_a.csv" "$OUT/" ;;
  feat)
    "$PY" -u scripts/extract_features.py --work "$WORK" --mode "$FMODE" --conds "$CONDS" --shard "${SHARD:-0/1}" 2>&1 | grep --line-buffered -v -i warn | tee "$OUT/feat.log"; rc=${PIPESTATUS[0]} ;;
  base)
    "$PY" -u scripts/eval_baselines.py --work "$WORK" --dataset "$DSET" --judge "$JUDGE" --conds "$CONDS" 2>&1 | grep --line-buffered -v -i warn | tail -50 > "$OUT/base.log"; rc=${PIPESTATUS[0]}
    cp "$WORK/articsync_v3/baseline_csv/"*"_${DSET}_"*.csv "$OUT/" 2>/dev/null ;;
  *) echo "unknown MODE $MODE"; rc=2 ;;
esac
echo "PART_DONE mode=$MODE rc=$rc $(( $(date +%s) - t0 ))s"
exit $rc
