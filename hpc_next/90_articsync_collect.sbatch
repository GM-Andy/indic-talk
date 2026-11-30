#!/bin/bash
# Copy ArticSync v3 text outputs (manifests, held-out results, logs) into OUT for harvesting.
# Read-only on the work tree. Env: OUT (output dir), WAIT_FOR (optional file to wait for, max WAIT_MIN minutes).
set -u
W=${WORK:-/scratch/tanmay.mohan.ug24/indicsync_v2}/articsync_v3
OUT=${OUT:?}
mkdir -p "$OUT"/{manifests,results_holdout,results_dev,logs}
if [ -n "${WAIT_FOR:-}" ]; then
  for i in $(seq 1 "${WAIT_MIN:-240}"); do [ -f "$WAIT_FOR" ] && break; sleep 60; done
fi
cp "$W"/manifests/*.csv "$OUT/manifests/" 2>/dev/null
cp "$W"/results_holdout/*.csv "$OUT/results_holdout/" 2>/dev/null
for d in results results_dev; do [ -d "$W/$d" ] && cp "$W/$d"/*.csv "$OUT/results_dev/" 2>/dev/null; done
grep -v -i "warn" "$W/logs/holdout_eval.log" > "$OUT/logs/holdout_eval.txt" 2>/dev/null
for f in "$W"/jobs/*.log; do tail -n 60 "$f" | cut -c1-300 > "$OUT/logs/$(basename "$f" .log).tail.txt"; done
cp "$W"/jobs/*.sbatch "$OUT/logs/" 2>/dev/null && for f in "$OUT"/logs/*.sbatch; do mv "$f" "$f.txt"; done
ls -la "$W" "$W/checkpoints" "$W/feats" "$W/baseline_csv" "$W/latentsync_b1" > "$OUT/logs/tree.txt" 2>&1
ls "$W/latentsync_b1/clips" 2>/dev/null | wc -l >> "$OUT/logs/tree.txt"
ps -u "$USER" -o pid,etime,%cpu,cmd 2>/dev/null | grep -c "evaluate.py --work" > "$OUT/logs/eval_procs.txt"
du -sh "$OUT"/*
echo DONE_COLLECT
