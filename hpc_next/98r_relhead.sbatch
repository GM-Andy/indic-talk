#!/bin/bash
# Label-free fix pilot (research/relhead/relhead.py; ArticSync relfix/DESIGN.md): heads that see tokens, the cosine
# band, or the band standardised per window, trained on a frozen English pilot judge's own arm; scored on pilot dev.
# Env: JUDGE (run under $W/runs, e.g. sn_EN_s0), SEED, MODES, STEPS, LIMIT, EVAL_SEL (sel = pilot dev, sel_c = wave 2).
#SBATCH --job-name=relhead
#SBATCH --account=tapas.pandit
#SBATCH --qos=faculty
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=04:00:00
set -uo pipefail
WORK=${WORK:-/scratch/tanmay.mohan.ug24/indicsync_v2}; W=$WORK/langpilot
CODE=${HPCQ_CODE:-$(cd "$(dirname "$0")/.." && pwd)}
OUT=${HPCQ_OUT:-/tmp/relhead}; mkdir -p "$OUT"
export XDG_CACHE_HOME=$WORK/cache/xdg MPLCONFIGDIR=$WORK/cache/mpl TORCHINDUCTOR_CACHE_DIR=$WORK/cache/inductor_${SLURM_JOB_ID:-x}
RUN=$W/relhead/${JUDGE}_s${SEED:-0}${TAG:-}; mkdir -p "$RUN"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$WORK/envs/indicsync2/bin/python" -u "$CODE/research/relhead/relhead.py" --crops "$W/crops" --utts "$W/sel/utts.csv,$W/sel_c/utts.csv" \
  --judge "$W/runs/$JUDGE" --arm_list "${ARM:-$W/arms_c/EN.txt}" --eval_utts "$W/${EVAL_SEL:-sel}/utts.csv" --out "$RUN" \
  --seed "${SEED:-0}" --modes "${MODES:-tok,toksim,rel,relc,relz}" --steps "${STEPS:-4000}" --limit "${LIMIT:-0}" \
  --curves "${CURVES:-1}" 2>&1 | grep -v -i warn | tee "$OUT/run.log"
rc=${PIPESTATUS[0]}
cp "$RUN"/*.csv "$RUN"/*.jsonl "$RUN"/*.json "$OUT/" 2>/dev/null
echo "RELHEAD_DONE rc=$rc"; exit $rc
