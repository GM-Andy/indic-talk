#!/bin/bash
# Language-balanced training with gradient reversal on the in-sync confidence (ArticSync fix/README.md), then
# the judge's own scores on pilot dev clips (dmhead.py --body none). Env: ARM (default MIXa), GRL, SEED, STEPS.
#SBATCH --job-name=grl
#SBATCH --account=h200_general
#SBATCH --qos=h200_general_qos
#SBATCH --partition=h200
#SBATCH --gres=gpu:nvidia_h200_nvl:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
set -uo pipefail
WORK=${WORK:-/scratch/tanmay.mohan.ug24/indicsync_v2}; W=$WORK/langpilot
CODE=${HPCQ_CODE:-$(cd "$(dirname "$0")/.." && pwd)}
OUT=${HPCQ_OUT:-/tmp/grl}; mkdir -p "$OUT"
export TORCHINDUCTOR_CACHE_DIR=$WORK/cache/inductor_${SLURM_JOB_ID:-x} XDG_CACHE_HOME=$WORK/cache/xdg HF_HUB_OFFLINE=1
ARM=${ARM:-MIXa}; UTTS=$W/sel/utts.csv,$W/sel_c/utts.csv
RUN=$W/grl/sn_${ARM}_grl${GRL}_s${SEED}; mkdir -p "$RUN"
PY=$WORK/envs/jev/bin/python
"$PY" -u "$CODE/research/dmhead/train.py" --crops "$W/crops" --arm_list "$W/arms_c/$ARM.txt" --out "$RUN" --seed "$SEED" \
  --steps "${STEPS:-30000}" --compile 0 --head mw --bs 128 --grl "$GRL" --utts "$UTTS" 2>&1 | grep -v -i warn | tee "$OUT/train.log"
"$PY" -u "$CODE/research/dmhead/dmhead.py" --crops "$W/crops" --utts "$UTTS" --eval_utts "$W/sel/utts.csv" --judge "$RUN" \
  --jev "$WORK/software/jev/tiny" --body none --out "$RUN/eval" 2>&1 | grep -v -i warn | tee -a "$OUT/train.log"
cp "$RUN"/*.jsonl "$RUN"/eval/scores.csv "$OUT/" 2>/dev/null; echo GRL_DONE
