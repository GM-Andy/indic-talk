#!/bin/bash
# StableSyncNet cells of the combined fix (ArticSync fix/COMBINED.md); code research/dmhead/ls_judge.py.
# MODE=prep_dev SHARD=i/k [SEL=sel|sel_c] : LatentSync-aligned crops of the eval clips of a selection (sel = pilot dev,
#   sel_c = wave 2: crops only, for the preregistered held-out read; no scores)
# MODE=train ARM=MIXa SEED=k : fine-tune the released StableSyncNet on an arm (same 3,000 steps as the EN and JA fine-tunes)
# MODE=export RUN=ls_EN_s0|base ARM=EN|MIXa : per-frame embeddings of the arm clips and the dev clips -> $W/ls_emb/<RUN>/
#   with SEL=sel_c: the wave-2 eval clips only (no scores)
# MODE=head RUN=.. ARM=.. BODY=none|jevfrozen SEED=k : decision head (or the judge's own score) on the exported embeddings;
#   with W2=1 the trained head scores the wave-2 clips (<run>/w2/)
#SBATCH --job-name=lscmb
#SBATCH --account=h200_general
#SBATCH --qos=h200_general_qos
#SBATCH --partition=h200
#SBATCH --gres=gpu:nvidia_h200_nvl:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
set -uo pipefail
WORK=${WORK:-/scratch/tanmay.mohan.ug24/indicsync_v2}; W=$WORK/langpilot
CODE=${HPCQ_CODE:-$(cd "$(dirname "$0")/.." && pwd)}
OUT=${HPCQ_OUT:-/tmp/lscmb}; mkdir -p "$OUT"
export TORCH_HOME=$WORK/cache/torch XDG_CACHE_HOME=$WORK/cache/xdg MPLCONFIGDIR=$WORK/cache/mpl HF_HUB_OFFLINE=1
export TMPDIR=$WORK/tmp_lscmb_${SLURM_JOB_ID:-$$}; mkdir -p "$TMPDIR"
LS=$WORK/software/LatentSync; PY=$WORK/envs/indicsync2/bin/python; LSJ=$CODE/research/dmhead/ls_judge.py
LIB=$WORK/mfa_env/lib/libstdc++.so.6
export PATH=$WORK/bin:$WORK/envs/indicsync2/bin:$PATH   # ffmpeg/ffprobe live in $WORK/bin
case "$MODE" in
  prep_dev)
    LD_PRELOAD=$LIB PATH=$WORK/envs/indicsync2/bin:$PATH "$PY" -u "$LSJ" prep --utts "$W/${SEL:-sel}/utts.csv" --tracks "$W/${SEL:-sel}/tracks.npz" \
      --raw "$W/raw" --crops "$W/ls_crops" --uids eval --shard "$SHARD" --ls "$LS" 2>&1 | grep -v -i warn | tee "$OUT/prep.log"
    rc=${PIPESTATUS[0]}; cp "$W"/ls_crops/_lsprep_*.csv "$OUT/" ;;
  train)
    "$PY" -u "$LSJ" lists --crops "$W/ls_crops" --arms_dir "$W/arms_c" --out "$W/ls_lists_c" | tee "$OUT/lists.log"
    export PATH=$WORK/envs/indicsync2/bin:$PATH FT_LANG=$ARM FT_SEED=$SEED FT_LISTS=$W/ls_lists_c FT_OUT=$W/runs/ls_${ARM}_s$SEED
    export FT_STEPS=${STEPS:-3000} FT_BS=${BS:-64} NEW_LIBSTDCXX=$LIB
    bash "$CODE/hpc_next/15_ft_syncnet.sbatch" 2>&1 | grep --line-buffered -v -i warn | tee "$OUT/train.log"; rc=${PIPESTATUS[0]} ;;
  export)
    CK=base; [ "$RUN" = base ] || CK=$W/runs/$RUN/final.pt
    U=$W/arms_c/$ARM.txt,eval; [ "${SEL:-sel}" = sel_c ] && U=eval
    LD_PRELOAD=$LIB PATH=$WORK/envs/indicsync2/bin:$PATH "$PY" -u "$LSJ" export --utts "$W/${SEL:-sel}/utts.csv" --crops "$W/ls_crops" \
      --uids "$U" --runs "$RUN=$CK" --out "$W/ls_emb/$RUN" --ls "$LS" 2>&1 | grep -v -iE "onnx|warn" | tee "$OUT/export.log"
    rc=${PIPESTATUS[0]}; ls "$W/ls_emb/$RUN" | wc -l | tee -a "$OUT/export.log" ;;
  head)
    RUNDIR=$W/dmhead/ls_${RUN}_${ARM}_${BODY}_s$SEED; mkdir -p "$RUNDIR"
    EVU=$W/sel/utts.csv; OD=$RUNDIR; LH=""
    if [ "${W2:-0}" = 1 ]; then EVU=$W/sel_c/utts.csv; OD=$RUNDIR/w2; mkdir -p "$OD"; [ "$BODY" = none ] || LH="--load_head $RUNDIR/head.pt"; fi
    "$WORK/envs/jev/bin/python" -u "$CODE/research/dmhead/dmhead.py" --emb_dir "$W/ls_emb/$RUN" --crops none --judge none \
      --utts "$W/sel/utts.csv,$W/sel_c/utts.csv" --arm_list "$W/arms_c/$ARM.txt" --eval_utts "$EVU" --stride 16 \
      --jev "$WORK/software/jev/tiny" --body "$BODY" --out "$OD" $LH --seed "$SEED" --steps "${STEPS:-6000}" --lr 5e-5 --lr_new "${LR_NEW:-1e-3}" --sim "${SIM:-0}" \
      2>&1 | grep -v -i warn | tee "$OUT/head.log"
    rc=${PIPESTATUS[0]}; cp "$OD"/*.csv "$OD"/*.jsonl "$OUT/" 2>/dev/null ;;
esac
rm -rf "$TMPDIR"; echo "LSCMB_DONE mode=$MODE rc=$rc"; exit $rc
