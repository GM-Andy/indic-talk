#!/bin/bash
# Runs several 98_dmhead_h200.sbatch cells one after another in one H200 allocation.
# ITEMS="JUDGE:BODY:SEED:TAG:SIM;..." (TAG may be empty); other env (W2, STEPS, ...) is passed through.
#SBATCH --job-name=dmpack
#SBATCH --account=h200_general
#SBATCH --qos=h200_general_qos
#SBATCH --partition=h200
#SBATCH --gres=gpu:nvidia_h200_nvl:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
set -uo pipefail
CODE=${HPCQ_CODE:-$(cd "$(dirname "$0")/.." && pwd)}
OUT=${HPCQ_OUT:-/tmp/dmpack}; mkdir -p "$OUT"
fails=0
IFS=';' read -ra items <<<"$ITEMS"
for it in "${items[@]}"; do
  IFS=: read -r j b s t m <<<"$it"
  d=$OUT/${j}_${b}_s$s$t; mkdir -p "$d"
  JUDGE=$j BODY=$b SEED=$s TAG=$t SIM=$m HPCQ_OUT=$d bash "$CODE/hpc_next/98_dmhead_h200.sbatch" > "$d/item.log" 2>&1 || fails=$((fails + 1))
  tail -1 "$d/item.log"
done
echo "DMPACK_DONE fails=$fails"; exit $fails
