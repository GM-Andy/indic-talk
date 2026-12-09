#!/bin/bash
# Training-language pilot (research/langpilot/PREREG.md), run by backlog workers.
# MODE=prep SHARD=i/k [NPROC=n]: crop faces + mel for downloaded clips (CPU).
# MODE=sheet [N=48]: PNG contact sheet of random crops (visual check).
# MODE=arms: build the matched arms from prepared clips (CPU).
# MODE=train ARM=EN|JA|MIXa|MIXb SEED=k [STEPS=n] [BS=n] [LR=x] [VAL=1] [TAG=name] [LIMIT=n] [NET=syncnet|tf]: one judge (GPU).
# MODE=eval RUNS=name,name,..: score the evaluation clips with trained judges (GPU).
# MODE=arms_c: the confirmation's five arms (build_arms_confirm.py) into $LP/arms_c.
# Confirmation (PREREG_CONFIRM.md): SEL=sel_c (selection dir), ARMS_DIR=arms_c, VAL_LANGS=ko.
# Fine-tunes (amendment 2): INIT_RUN=<run tag> or INIT_W2L=1 (Wav2Lip's released expert), TRAIN_PART=all|audio|video.
set -u
export WORK=${WORK:-/scratch/tanmay.mohan.ug24/indicsync_v2}
CODE=${HPCQ_CODE:-$(cd "$(dirname "$0")/.." && pwd)}
export TORCH_HOME=$WORK/cache/torch XDG_CACHE_HOME=$WORK/cache/xdg MPLCONFIGDIR=$WORK/cache/mpl
export TRITON_CACHE_DIR=$WORK/cache/triton TORCHINDUCTOR_CACHE_DIR=$WORK/cache/inductor
# one inductor cache per Slurm job: parallel jobs sharing one cache corrupted an autotune entry (8 Dec)
export TORCHINDUCTOR_CACHE_DIR=$WORK/cache/inductor_job/${SLURM_JOB_ID:-$$}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${OMP_NUM_THREADS:-4} PATH=$WORK/bin:$PATH
cd "$CODE"
PY="$WORK/envs/indicsync2/bin/python"
LP=$WORK/langpilot; OUT=${OUT:-/tmp}; SELD=$LP/${SEL:-sel}; ARMD=$LP/${ARMS_DIR:-arms}; mkdir -p "$OUT" "$LP/crops" "$LP/arms" "$LP/runs" "$LP/scores"
t0=$(date +%s)
case "$MODE" in
  fetch)  # gzip a scores CSV into OUT so it fits under the queue's per-file limit (FILE=name in scores/)
    gzip -9c "$LP/scores/$FILE" > "$OUT/$FILE.gz"; rc=$?; ls -la "$OUT" ;;
  prep)
    "$PY" -u langpilot/prep.py "$SELD/utts.csv" "$SELD/tracks.npz" "$LP/raw" "$LP/crops" "$SHARD" "${NPROC:-8}" 2>&1 | tee "$OUT/prep.log"
    rc=${PIPESTATUS[0]}; cp "$LP"/crops/_prep_*.csv "$OUT/" ;;
  sheet)
    "$PY" -u langpilot/contact.py "$LP/crops" "$OUT/contact_sheet.png" "${N:-48}" ${SGLOB:+"$SGLOB"}; rc=$? ;;
  arms)
    "$PY" -u langpilot/build_arms.py "$LP/sel/utts.csv" "$LP/crops" "$LP/arms" 2>&1 | tee "$OUT/arms.log"
    rc=${PIPESTATUS[0]}; cp "$LP/arms/arms_summary.csv" "$OUT/" ;;
  arms_c)
    "$PY" -u langpilot/build_arms_confirm.py "$LP/sel/utts.csv" "$LP/sel_c/utts.csv" "$LP/crops" "$LP/arms_c" 2>&1 | tee "$OUT/arms.log"
    rc=${PIPESTATUS[0]}; cp "$LP/arms_c/arms_summary.csv" "$OUT/" ;;
  train)
    NAME=${TAG:-${ARM}_s${SEED}}; R=$LP/runs/$NAME; mkdir -p "$R"
    V=""; if [ "${VAL:-0}" = 1 ]; then
      "$PY" -c "import csv;print('\n'.join(r['uid'] for r in csv.DictReader(open('$LP/sel/utts.csv')) if r['role']=='eval' and r['lang'] in '${VAL_LANGS:-ko,zh}'.split(',')))" > "$R/val.txt"
      V="--val_list $R/val.txt"; fi
    INIT=""; [ -n "${INIT_RUN:-}" ] && INIT="--init $LP/runs/$INIT_RUN/model.pt"
    [ "${INIT_W2L:-0}" = 1 ] && INIT="--init $WORK/software/judges/lipsync_expert.pth"
    "$PY" -u langpilot/train.py --crops "$LP/crops" --arm_list "$ARMD/$ARM.txt" --out "$R" --seed "$SEED" \
      --steps "${STEPS:-40000}" --bs "${BS:-256}" --lr "${LR:-1e-4}" --compile "${COMPILE:-1}" --head "${HEAD:-w2l}" --arch "${NET:-syncnet}" --warmup "${WARMUP:-0}" --train_part "${TRAIN_PART:-all}" $INIT --limit "${LIMIT:-0}" $V 2>&1 \
      | grep --line-buffered -v -i warn | tee "$OUT/train.log"
    rc=${PIPESTATUS[0]}; cp "$R/train_log.jsonl" "$OUT/" ;;
  eval)
    RS=""; for r in ${RUNS//,/ }; do RS="$RS,$LP/runs/$r"; done
    "$PY" -u langpilot/evaluate.py --crops "$LP/crops" --utts "$SELD/utts.csv" --runs "${RS#,}" \
      --out "$LP/scores/${OUTNAME:-scores}.csv" --role "${ROLE:-eval}" --sample "${SAMPLE:-0}" 2>&1 | tee "$OUT/eval.log"
    rc=${PIPESTATUS[0]}; cp "$LP/scores/${OUTNAME:-scores}.csv" "$OUT/" ;;
  *) echo "unknown MODE=$MODE"; rc=2 ;;
esac
echo "elapsed $(( $(date +%s) - t0 )) s, rc=$rc"
exit $rc
