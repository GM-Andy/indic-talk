#!/bin/bash
# Synchformer and ArticSync cells of the combined fix (ArticSync fix/COMBINED.md); code research/dmhead/{sf,as}_export.py.
# MODE=sf_export : Synchformer LRS3 per-frame embeddings of the EN and MIXa arm clips and the pilot dev clips (never
#                  wave 2), plus its own scores on the dev clips -> $W/sf_emb/sf_lrs3/{emb,scores.csv}
# MODE=as_export SEED=k : the same for ArticSync BiEncoder-1D seed k -> $W/as_emb/as_s<k>/
# W2=1 with sf_export or as_export: embeddings and own scores of the wave-2 eval clips only -> <emb dir>/scores_w2.csv
# MODE=head JUDGE=sf_lrs3|as_s<k> ARM=EN|MIXa BODY=jevfrozen SIM=0|1 SEED=k [LR_NEW STEPS P_WRONG TAG] : decision head on those embeddings; with W2=1 the trained head scores the wave-2 clips (<run>/w2/)
#SBATCH --job-name=sfas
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
OUT=${HPCQ_OUT:-/tmp/sfas}; mkdir -p "$OUT"
export TORCH_HOME=$WORK/cache/torch XDG_CACHE_HOME=$WORK/cache/xdg MPLCONFIGDIR=$WORK/cache/mpl HF_HOME=$WORK/cache/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PATH=$WORK/bin:$WORK/envs/indicsync2/bin:$PATH
export TMPDIR=$WORK/tmp_sfas_${SLURM_JOB_ID:-$$}; mkdir -p "$TMPDIR"
export PYTHONPATH=$CODE:$CODE/hpc_next:$WORK/software/judges/pylib
PY=$WORK/envs/indicsync2/bin/python; D=$CODE/research/dmhead
UT=$W/sel/utts.csv,$W/sel_c/utts.csv; ARMS=$W/arms_c/EN.txt,$W/arms_c/MIXa.txt
EV=$W/sel/utts.csv; PARTS="$ARMS:0 eval:1"
[ "${W2:-0}" = 1 ] && EV=$W/sel_c/utts.csv && PARTS="eval:1"
finish_scores() {
  if [ "${W2:-0}" = 1 ]; then mv "$E/scores.csv" "$E/scores_w2.csv"; cp "$E/scores_dev.csv" "$E/scores.csv"; cp "$E/scores_w2.csv" "$OUT/"
  else cp "$E/scores.csv" "$OUT/"; fi
}
case "$MODE" in
  sf_export)
    E=$W/sf_emb/sf_lrs3; mkdir -p "$E"
    [ "${W2:-0}" = 1 ] && cp "$E/scores.csv" "$E/scores_dev.csv"
    for part in $PARTS; do
      "$PY" -u "$D/sf_export.py" --utts "$UT" --uids "${part%:*}" --eval_utts "$EV" --crops "$W/ls_crops" --out "$E" \
        --sy "$WORK/software/Synchformer" --work "$WORK" --hpcnext "$CODE/hpc_next" --score "${part##*:}" 2>&1 | grep -v -i warn | tee -a "$OUT/export.log"
    done
    rc=${PIPESTATUS[0]}; finish_scores ;;
  as_export)
    E=$W/as_emb/as_s$SEED; mkdir -p "$E"
    [ "${W2:-0}" = 1 ] && cp "$E/scores.csv" "$E/scores_dev.csv"
    for part in $PARTS; do
      "$PY" -u "$D/as_export.py" --utts "$UT" --uids "${part%:*}" --eval_utts "$EV" --crops "$W/ls_crops" --out "$E" \
        --ckpt "$WORK/articsync_v3/checkpoints/BiEncoder-1D_s$SEED.pt" --sw_root "$WORK/software" --code "$CODE" --score "${part##*:}" \
        2>&1 | grep -v -i warn | tee -a "$OUT/export.log"
    done
    rc=${PIPESTATUS[0]}; finish_scores ;;
  head)
    E=$W/sf_emb/$JUDGE; [[ $JUDGE == as_* ]] && E=$W/as_emb/$JUDGE
    RUNDIR=$W/dmhead/${JUDGE}_${ARM}_${BODY}_sim${SIM:-0}${TAG:+_$TAG}_s$SEED; mkdir -p "$RUNDIR"
    EVU=$W/sel/utts.csv; OD=$RUNDIR; LH=""
    if [ "${W2:-0}" = 1 ]; then EVU=$W/sel_c/utts.csv; OD=$RUNDIR/w2; mkdir -p "$OD"; [ "$BODY" = none ] || LH="--load_head $RUNDIR/head.pt"; fi
    env -u PYTHONPATH "$WORK/envs/jev/bin/python" -u "$D/dmhead.py" --emb_dir "$E/emb" --crops none --judge none --utts "$UT" \
      --arm_list "$W/arms_c/$ARM.txt" --eval_utts "$EVU" --stride 16 --jev "$WORK/software/jev/tiny" --body "$BODY" \
      --out "$OD" $LH --seed "$SEED" --steps "${STEPS:-6000}" --lr 5e-5 --lr_new "${LR_NEW:-1e-3}" --sim "${SIM:-0}" \
      --p_wrong "${P_WRONG:-0.3}" 2>&1 | grep -v -i warn | tee "$OUT/head.log"
    rc=${PIPESTATUS[0]}; cp "$OD"/*.csv "$OD"/*.jsonl "$OUT/" 2>/dev/null ;;
esac
rm -rf "$TMPDIR"; echo "SFAS_DONE mode=$MODE rc=$rc"; exit $rc
