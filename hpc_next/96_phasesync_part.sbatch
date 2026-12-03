#!/bin/bash
# One piece of the PhaseSync experiments (research/PREREG_PHASESYNC.md), run by backlog workers.
# MODE=train ARM=<arm> SEED=<k> [STEPS=..] [CKPT=dir]: one seed (scripts/train.py, GPU).
# MODE=lrs3match: find the LRS3 test clips in the flat mp4 dump (scripts/lrs3_match.py, CPU).
# MODE=eval ARMS=a,b,.. DS=dev|vb2_b1|zeroshot_6lang [CKPT=dir] [FLAG=arm] [REFS=a,b] [RES=name]: score arms.
set -u
export WORK=${WORK:-/scratch/tanmay.mohan.ug24/indicsync_v2}
CODE=$(cd "$(dirname "$0")/.." && pwd)
export TORCH_HOME=$WORK/cache/torch XDG_CACHE_HOME=$WORK/cache/xdg HF_HOME=$WORK/cache/huggingface MPLCONFIGDIR=$WORK/cache/mpl
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${OMP_NUM_THREADS:-4}
export PYTHONPATH=$CODE:$CODE/hpc_next:$CODE/scripts
cd "$CODE"
PY="$WORK/envs/indicsync2/bin/python"
OUT=${OUT:-/tmp}; mkdir -p "$OUT"
CKPT=${CKPT:-$WORK/articsync_v3/checkpoints}; mkdir -p "$CKPT"
t0=$(date +%s)
case "$MODE" in
  train)
    "$PY" -u scripts/train.py --work "$WORK" --arms "$ARM" --seeds "$SEED" --steps "${STEPS:-2800}" --out "$CKPT" \
      2>&1 | grep -v -i warn | tee "$OUT/train.log"; rc=${PIPESTATUS[0]} ;;
  eval)
    RES=$WORK/articsync_v3/results_phasesync/${RES:-eval}_${DS}; mkdir -p "$RES"
    if [ "$DS" = "dev" ]; then
      "$PY" -u scripts/evaluate.py --work "$WORK" --phase dev --arms "$ARMS" --ckpt_dir "$CKPT" --workers 1 \
        --save_clip_scores --out "$RES" 2>&1 | grep -v -i warn
    else
      "$PY" -u scripts/evaluate.py --work "$WORK" --phase holdout --arms "$ARMS" --ckpt_dir "$CKPT" --flagship "${FLAG:-PhaseSync}" \
        --refs "${REFS:-}" --n_boot "${N_BOOT:-1000}" --workers 1 --datasets "$DS" --skip_extras --save_clip_scores \
        --out "$RES" 2>&1 | grep -v -i warn
    fi
    rc=${PIPESTATUS[0]}; cp "$RES"/*.csv "$OUT/" 2>/dev/null ;;
  lrs3match)
    "$PY" -u scripts/lrs3_match.py --lrs3 "$WORK/lrs3" --threads "${OMP_NUM_THREADS:-16}" 2>&1 | tee "$OUT/lrs3_match.log"
    rc=${PIPESTATUS[0]}; cp "$WORK/lrs3/test_match.csv" "$OUT/" 2>/dev/null ;;
  lrs3ext)    # VTP/MultiVSR + MMS features for the matched LRS3 test clips (GPU)
    "$PY" -u scripts/extract_features.py --work "$WORK" --mode lrs3_test --shard "${SHARD:-0/1}" 2>&1 | grep -v -i warn | tee "$OUT/lrs3ext.log"
    rc=${PIPESTATUS[0]}; cp "$WORK/articsync_v3/manifests/test_lrs3.csv" "$OUT/" 2>/dev/null ;;
  lrs3speech) # English speech encoders on the same clips (needs lrs3ext)
    "$PY" -u scripts/extract_speech.py --work "$WORK" --sets lrs3_test --shard "${SHARD:-0/1}" 2>&1 | grep -v -i warn | tee "$OUT/lrs3speech.log"
    rc=${PIPESTATUS[0]} ;;
  lrs3sf)     # Synchformer's own encoders (TAG=sf_lrs3|sf_as)
    "$PY" -u scripts/extract_synchformer_feats.py --work "$WORK" --tag "$TAG" --sets lrs3_test --shard "${SHARD:-0/1}" 2>&1 | grep -v -i warn | tee "$OUT/lrs3sf.log"
    rc=${PIPESTATUS[0]} ;;
  lrs3eval)   # VocaLiST offset protocol on LRS3 test for every listed arm
    RES=$WORK/articsync_v3/results_phasesync/lrs3_${RES:-eval}; mkdir -p "$RES"
    "$PY" -u scripts/lrs3_eval.py --work "$WORK" --arms "$ARMS" --ckpt_dir "$CKPT" --out "$RES" 2>&1 | grep -v -i warn | tee "$OUT/lrs3eval.log"
    rc=${PIPESTATUS[0]}; cp "$RES"/*.csv "$OUT/" 2>/dev/null ;;
  lrs3sfp)    # Synchformer's own LRS3 protocol (scripts/lrs3_sf_protocol.py). STEP: manifest|ext|speech|sffeat|released|heads
    RES=$WORK/articsync_v3/results_phasesync/lrs3sf; mkdir -p "$RES"
    case $STEP in
      manifest) n=$(ls "$WORK"/lrs3/sf/.done_* 2>/dev/null | wc -l); [ "$n" -ge 100 ] || { echo "fetch incomplete: $n/100 tars"; exit 1; }
                "$PY" -u scripts/lrs3_sf_protocol.py --work "$WORK" --mode manifest --out "$RES" 2>&1 | tee "$OUT/lrs3sf.log" ;;
      ext)      "$PY" -u scripts/extract_features.py --work "$WORK" --mode lrs3_sf --shard "${SHARD:-0/1}" 2>&1 | grep -v -i warn | tee "$OUT/lrs3sf.log" ;;
      speech)   "$PY" -u scripts/extract_speech.py --work "$WORK" --sets lrs3_sf --shard "${SHARD:-0/1}" 2>&1 | grep -v -i warn | tee "$OUT/lrs3sf.log" ;;
      sffeat)   "$PY" -u scripts/extract_synchformer_feats.py --work "$WORK" --tag "$TAG" --sets lrs3_sf --shard "${SHARD:-0/1}" 2>&1 | grep -v -i warn | tee "$OUT/lrs3sf.log" ;;
      released) "$PY" -u scripts/lrs3_sf_protocol.py --work "$WORK" --mode released --out "$RES" 2>&1 | grep -v -i warn | tee "$OUT/lrs3sf.log" ;;
      heads)    "$PY" -u scripts/lrs3_sf_protocol.py --work "$WORK" --mode heads --arms "$ARMS" --ckpt_dir "$CKPT" --out "$RES" 2>&1 | grep -v -i warn | tee "$OUT/lrs3sf.log" ;;
      *) echo "unknown STEP $STEP"; false ;;
    esac
    rc=${PIPESTATUS[0]}; cp "$RES"/lrs3sf_released.csv "$RES"/lrs3sf_heads*.csv "$OUT/" 2>/dev/null; cp "$WORK/articsync_v3/manifests/test_lrs3sf.csv" "$OUT/" 2>/dev/null ;;
  *) echo "unknown MODE $MODE"; rc=2 ;;
esac
echo "PART_DONE mode=$MODE rc=$rc $(( $(date +%s) - t0 ))s"
exit $rc
