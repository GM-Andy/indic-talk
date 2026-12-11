#!/bin/bash
# Merging ablation (ArticSync fix/README.md candidate 5): fine-tune a pilot English judge on one arm (a branch).
# Env: BASE (run name under $W/runs, e.g. sn_EN_s0), ARM (EN|JA), SEED, STEPS.
#SBATCH --job-name=mergebr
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
OUT=${HPCQ_OUT:-/tmp/mergebr}; mkdir -p "$OUT"
export TORCHINDUCTOR_CACHE_DIR=$WORK/cache/inductor_${SLURM_JOB_ID:-x} XDG_CACHE_HOME=$WORK/cache/xdg
RUN=$W/merge/${BASE}_br${ARM}_s${SEED}; mkdir -p "$RUN"
"$WORK/envs/jev/bin/python" -u "$CODE/research/dmhead/train.py" --crops "$W/crops" --arm_list "$W/arms_c/$ARM.txt" \
  --out "$RUN" --seed "$SEED" --steps "${STEPS:-10000}" --compile 0 --head mw --bs 128 --init "$W/runs/$BASE/model.pt" --lr "${LR:-5e-5}" \
  2>&1 | grep -v -i warn | tee "$OUT/train.log"
rc=${PIPESTATUS[0]}; cp "$RUN"/*.jsonl "$OUT/" 2>/dev/null; echo "MERGEBR_DONE rc=$rc"; exit $rc
