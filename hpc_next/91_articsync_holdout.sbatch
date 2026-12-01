#!/bin/bash
# Held-out (Split-B1) evaluation of all frozen ArticSync checkpoints and baselines.
# Env: DATASETS (vb2_b1 | zeroshot_6lang | both), EXTRAS=0 to skip bilingual/LatentSync/permuted/latency, OUT.
set -u
export WORK=${WORK:-/scratch/tanmay.mohan.ug24/indicsync_v2}
CODE=$(cd "$(dirname "$0")/.." && pwd)
export TORCH_HOME=$WORK/cache/torch XDG_CACHE_HOME=$WORK/cache/xdg HF_HOME=$WORK/cache/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${OMP_NUM_THREADS:-8}
export PYTHONPATH=$CODE:$CODE/hpc_next
cd "$CODE"
X=""; [ "${EXTRAS:-1}" = "0" ] && X="--skip_extras"
"$WORK/envs/indicsync2/bin/python" -u scripts/evaluate.py --work "$WORK" --phase holdout \
  --flagship "${FLAGSHIP:-ArticSync-ACV-Lite}" --n_boot 1000 --workers "${WORKERS:-0}" --datasets "${DATASETS:-vb2_b1,zeroshot_6lang}" $X \
  --out "${RESDIR:-$WORK/articsync_v3/results_holdout}" 2>&1 | grep -v -i "warn"
rc=${PIPESTATUS[0]}
mkdir -p "${OUT:-/tmp}"; cp "${RESDIR:-$WORK/articsync_v3/results_holdout}"/*.csv "${OUT:-/tmp}/" 2>/dev/null
exit $rc
