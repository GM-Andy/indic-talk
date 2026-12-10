#!/bin/bash
# Training-language pilot (research/langpilot/PREREG.md), run by backlog workers.
# MODE=prep SHARD=i/k [NPROC=n]: crop faces + mel for downloaded clips (CPU).
# MODE=sheet [N=48]: PNG contact sheet of random crops (visual check).
# MODE=arms: build the matched arms from prepared clips (CPU).
# MODE=train ARM=EN|JA|MIXa|MIXb SEED=k [STEPS=n] [BS=n] [LR=x] [VAL=1] [TAG=name] [LIMIT=n] [NET=syncnet|tf]: one judge (GPU).
# MODE=eval RUNS=name,name,..: score the evaluation clips with trained judges (GPU).
# MODE=ls_prep SHARD=i/k | ls_train ARM SEED | ls_eval RUNS: StableSyncNet arm of amendment 2 (langpilot/ls_judge.py).
# MODE=fetch FILE=name: gzip a scores CSV into the job output.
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
  ls_prep)  # StableSyncNet arm (amendment 2): LatentSync-aligned 256 px clips for EN, JA arms + wave 2 eval
    export LD_PRELOAD=$WORK/mfa_env/lib/libstdc++.so.6 PATH=$WORK/envs/indicsync2/bin:$PATH TMPDIR=$WORK/tmp_lsprep_${SLURM_JOB_ID:-$$}
    mkdir -p "$TMPDIR"
    "$PY" -u langpilot/ls_judge.py prep --utts "$SELD/utts.csv" --tracks "$LP/sel/tracks.npz,$SELD/tracks.npz" --raw "$LP/raw" \
      --crops "$LP/ls_crops" --uids "$ARMD/EN.txt,$ARMD/JA.txt,eval" --shard "$SHARD" --ls "$WORK/software/LatentSync" 2>&1 | tee "$OUT/lsprep.log"
    rc=${PIPESTATUS[0]}; cp "$LP"/ls_crops/_lsprep_*.csv "$OUT/" ;;
  ls_train)  # ARM=EN|JA SEED=k: LatentSync's own trainer from stable_syncnet.pt (hpc_next/15_ft_syncnet.sbatch)
    "$PY" -u langpilot/ls_judge.py lists --crops "$LP/ls_crops" --arms_dir "$ARMD" --out "$LP/ls_lists" | tee "$OUT/lists.log"
    export PATH=$WORK/envs/indicsync2/bin:$PATH FT_LANG=$ARM FT_SEED=$SEED FT_LISTS=$LP/ls_lists FT_OUT=$LP/runs/ls_${ARM}_s$SEED
    export FT_STEPS=${STEPS:-3000} FT_BS=${BS:-64} NEW_LIBSTDCXX=$WORK/mfa_env/lib/libstdc++.so.6
    bash hpc_next/15_ft_syncnet.sbatch 2>&1 | grep --line-buffered -v -i warn | tee "$OUT/train.log"; rc=${PIPESTATUS[0]} ;;
  ls_eval)  # RUNS=name=ckpt,... (ckpt base = released): wave 2 scores
    RS=""; for r in ${RUNS//,/ }; do n=${r%%=*}; c=${r#*=}; [ "$c" = base ] || c=$LP/runs/$c/final.pt; RS="$RS,$n=$c"; done
    "$PY" -u langpilot/ls_judge.py eval --utts "$SELD/utts.csv" --crops "$LP/ls_crops" --runs "${RS#,}" \
      --out "$LP/scores/${OUTNAME:-scores_ls}.csv" --ls "$WORK/software/LatentSync" 2>&1 | grep --line-buffered -v -iE "onnx|warn" | tee "$OUT/eval.log"
    rc=${PIPESTATUS[0]}; cp "$LP/scores/${OUTNAME:-scores_ls}.csv" "$OUT/" ;;
  fetch)  # split a scores CSV into parts under the queue's 5 MB file limit (FILE=name in scores/)
    f=$LP/scores/$FILE; h=$(head -1 "$f"); tail -n +2 "$f" | split -l 40000 -d - "$OUT/${FILE%.csv}.part"
    for p in "$OUT"/*.part*; do { echo "$h"; cat "$p"; } > "$p.csv"; rm "$p"; done; rc=0; ls -la "$OUT" ;;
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
