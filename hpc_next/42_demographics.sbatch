#!/bin/bash
# Data check: inferred gender, age and F0 per clip (research/datacheck/speaker_demographics.py), CPU only.
# Env: one of TABLE=csv (audit table or ArticSync manifest; DATASET names a manifest),
#      or LP_UTTS=csv LP_RAW=dir LP_ROLE=train|eval|all (langpilot selection, DATASET prefix);
#      PER_SPK=k, SHARD=i/k, OUT_NAME, OUT. Model in $WORK/software/agegender (hpcq/login/fetch_agegender.sh).
#SBATCH --job-name=demog
#SBATCH --account=general
#SBATCH --qos=general
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=12:00:00
export WORK=${WORK:-/scratch/tanmay.mohan.ug24/indicsync_v2}
export PATH="$WORK/bin:$PATH"
set -uo pipefail
CODE=${HPCQ_CODE:-$(cd "$(dirname "$0")/.." && pwd)}
OUT=${OUT:-${HPCQ_OUT:-$WORK/datacheck_out}}
export MPLCONFIGDIR=$WORK/cache/mpl XDG_CACHE_HOME=$WORK/cache HF_HOME=$WORK/cache/hf NUMBA_CACHE_DIR=$WORK/cache/numba
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-8}} TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
mkdir -p "$OUT" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"
PY=${VENV:-$WORK/envs/indicsync2}/bin/python
if [ -n "${LP_UTTS:-}" ]; then
  SRC=(--lp "$LP_UTTS" "$LP_RAW" --role "${LP_ROLE:-all}")
else
  SRC=(--table "$TABLE")
fi
"$PY" -u "$CODE/research/datacheck/speaker_demographics.py" "${SRC[@]}" --dataset "${DATASET:-langpilot}" \
  --per_spk "${PER_SPK:-0}" --model "$WORK/software/agegender" --out "$OUT/${OUT_NAME:-demog}.csv" \
  --shard "${SHARD:-0/1}" --threads "$OMP_NUM_THREADS" 2>&1 | grep --line-buffered -v -iE 'warn|Loading weights'
rc=${PIPESTATUS[0]}
"$PY" -c "import pandas as pd; d=pd.read_csv('$OUT/${OUT_NAME:-demog}.csv'); print(len(d),'rows; errors',d.error.notna().sum()); print(d.groupby('lang')[['p_female','age','f0_med']].mean().round(2))"
exit $rc
