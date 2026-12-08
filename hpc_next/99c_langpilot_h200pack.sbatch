#!/bin/bash
# Several training runs of hpc_next/99_langpilot.sbatch side by side on one H200 (141 GB; one run needs
# about 17 to 30 GB). Runs are independent and none measures wall-clock time, so sharing the GPU does
# not change results.
# LANES=TAG:ARM:SEED:NET[:LR],TAG:...  plus the usual train env (HEAD, BS, STEPS, VAL). Each lane writes
# to $OUT/<TAG>/.
#SBATCH --account=h200_general
#SBATCH --qos=h200_general_qos
CODE=${HPCQ_CODE:-$(cd "$(dirname "$0")/.." && pwd)}
export MODE=train HPCQ_CODE=$CODE
BASE=$OUT; pids=()
for lane in ${LANES//,/ }; do
  IFS=: read -r tag arm seed net lr <<< "$lane"
  mkdir -p "$BASE/$tag"
  ( export TAG=$tag ARM=$arm SEED=$seed NET=$net OUT=$BASE/$tag; [ -n "$lr" ] && export LR=$lr
    bash "$CODE/hpc_next/99_langpilot.sbatch" > "$BASE/$tag/lane.log" 2>&1 ) &
  pids+=($!); sleep 20
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
echo "lanes done, rc=$rc"; exit $rc
