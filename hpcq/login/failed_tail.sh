#!/bin/bash
# Read-only: for every failed task, its exit code, minutes, worker, and the last 3 non-noise log lines.
B=/scratch/tanmay.mohan.ug24/hpcq/backlog
for f in $B/failed/*.json; do i=$(basename $f .json)
  python3 - "$f" <<'PY'
import json,sys; d=json.load(open(sys.argv[1])); print("####", d["id"], "exit", d.get("exit_code"), "min", d.get("minutes"), "fin", d.get("finished"), "w", d.get("worker"))
PY
  grep -v "inference_feedback\|onnxruntime\|^$" $B/out/$i/task.log 2>/dev/null | tail -n 3 | cut -c1-260
done
