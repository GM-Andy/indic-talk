#!/bin/bash
# Merge the EN and JA branches of one pilot judge (research/dmhead/merge.py), then score each merged judge on pilot
# dev clips with dmhead.py --body none. Env: SEED (branch seed k; base sn_EN_s<k>).
#SBATCH --job-name=mergeev
#SBATCH --account=h200_general
#SBATCH --qos=h200_general_qos
#SBATCH --partition=h200
#SBATCH --gres=gpu:nvidia_h200_nvl:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
set -uo pipefail
WORK=${WORK:-/scratch/tanmay.mohan.ug24/indicsync_v2}; W=$WORK/langpilot
CODE=${HPCQ_CODE:-$(cd "$(dirname "$0")/.." && pwd)}
OUT=${HPCQ_OUT:-/tmp/mergeev}; mkdir -p "$OUT"
export XDG_CACHE_HOME=$WORK/cache/xdg HF_HUB_OFFLINE=1
PY=$WORK/envs/jev/bin/python; S=$SEED; M=$W/merge/merged_s$S
"$PY" -u "$CODE/research/dmhead/merge.py" --base "$W/runs/sn_EN_s$S/model.pt" --en "$W/merge/sn_EN_s${S}_brEN_s$S/model.pt" \
  --ja "$W/merge/sn_EN_s${S}_brJA_s$S/model.pt" --crops "$W/crops" --en_list "$W/arms_c/EN.txt" --ja_list "$W/arms_c/JA.txt" \
  --out "$M" 2>&1 | grep -v -i warn | tee "$OUT/merge.log"
for meth in avg ties dare fisher regmean en_branch ja_branch; do
  [ -f "$M/$meth/model.pt" ] || { echo "missing $meth"; continue; }
  "$PY" -u "$CODE/research/dmhead/dmhead.py" --crops "$W/crops" --utts "$W/sel/utts.csv,$W/sel_c/utts.csv" \
    --eval_utts "$W/sel/utts.csv" --judge "$M/$meth" --jev "$WORK/software/jev/tiny" --body none --out "$M/$meth/eval" \
    2>&1 | grep -v -i warn | tail -2 | tee -a "$OUT/merge.log"
  cp "$M/$meth/eval/scores.csv" "$OUT/scores_$meth.csv"
done
echo MERGEEV_DONE
