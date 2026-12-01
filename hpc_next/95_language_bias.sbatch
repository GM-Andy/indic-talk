#!/bin/bash
# Per-judge language-label permutation test on the held-out sets (scripts/language_bias_test.py). CPU.
set -u
export WORK=${WORK:-/scratch/tanmay.mohan.ug24/indicsync_v2}
CODE=$(cd "$(dirname "$0")/.." && pwd)
export TORCH_HOME=$WORK/cache/torch XDG_CACHE_HOME=$WORK/cache/xdg HF_HOME=$WORK/cache/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} MKL_NUM_THREADS=${OMP_NUM_THREADS:-2}
export PYTHONPATH=$CODE:$CODE/hpc_next
cd "$CODE"
RES=$WORK/articsync_v3/results_language_bias
mkdir -p "$RES" "${OUT:-/tmp}"
"$WORK/envs/indicsync2/bin/python" -u scripts/language_bias_test.py --work "$WORK" --out "$RES" --n_perm "${N_PERM:-10000}" --workers "${WORKERS:-6}" 2>&1 | grep -v -i warn
rc=${PIPESTATUS[0]}
cp "$RES"/*.csv "${OUT:-/tmp}/" 2>/dev/null
exit $rc
