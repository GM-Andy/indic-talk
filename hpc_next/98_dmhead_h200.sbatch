#!/bin/bash
# Decision-model head on a frozen pilot judge (research/dmhead/dmhead.py; ArticSync fix/DM_HEAD.md).
# Env: JUDGE (run name under $W/runs, e.g. sn_EN_s0), BODY (jev|rand|none), SEED, STEPS, LR, LIMIT, TAG.
# W2=1: score the wave-2 eval clips with the head already trained in the run dir (no training) -> <run>/w2/
#SBATCH --job-name=dmhead
#SBATCH --account=h200_general
#SBATCH --qos=h200_general_qos
#SBATCH --partition=h200
#SBATCH --gres=gpu:nvidia_h200_nvl:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
set -uo pipefail
WORK=${WORK:-/scratch/tanmay.mohan.ug24/indicsync_v2}; W=$WORK/langpilot
CODE=${HPCQ_CODE:-$(cd "$(dirname "$0")/.." && pwd)}
OUT=${HPCQ_OUT:-/tmp/dmhead}; mkdir -p "$OUT"
export HF_HOME=$WORK/cache/huggingface XDG_CACHE_HOME=$WORK/cache/xdg MPLCONFIGDIR=$WORK/cache/mpl HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCHINDUCTOR_CACHE_DIR=$WORK/cache/inductor_${SLURM_JOB_ID:-x}
ARM=${ARM:-$W/arms_c/EN.txt}
UTTS=${UTTS:-$W/sel/utts.csv,$W/sel_c/utts.csv}
RUN=$W/dmhead/${JUDGE}_${BODY}_s${SEED:-0}${TAG:-}; mkdir -p "$RUN"
EVU=$W/sel/utts.csv; OD=$RUN; LH=""
if [ "${W2:-0}" = 1 ]; then EVU=$W/sel_c/utts.csv; OD=$RUN/w2; mkdir -p "$OD"; [ "$BODY" = none ] || LH="--load_head $RUN/head.pt"; fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$WORK/envs/jev/bin/python" -u "$CODE/research/dmhead/dmhead.py" --crops "$W/crops" --utts "$UTTS" --judge "${JUDGE_DIR:-$W/runs/$JUDGE}" \
  --arm_list "$ARM" --eval_utts "$EVU" --stride "${STRIDE:-16}" --jev "$WORK/software/jev/tiny" --body "$BODY" --out "$OD" $LH --seed "${SEED:-0}" \
  --steps "${STEPS:-4000}" --lr "${LR:-5e-5}" --lr_new "${LR_NEW:-1e-3}" --sim "${SIM:-0}" --limit "${LIMIT:-0}" 2>&1 | grep -v -i warn | tee "$OUT/run.log"
rc=${PIPESTATUS[0]}
cp "$OD"/*.csv "$OD"/*.jsonl "$OUT/" 2>/dev/null
echo "DMHEAD_DONE rc=$rc"; exit $rc
