#!/bin/bash
# Moves failed tasks back to todo KEEPING their own code snapshot and spec (unlike backlog_publish REQUEUE,
# which rebuilds the task from this tree's backlog JSON). Output dir is moved aside. Usage: requeue_raw.sh ID [ID ...]
B=/scratch/tanmay.mohan.ug24/hpcq/backlog
for i in "$@"; do
  f=""; for st in failed external done; do [ -f $B/$st/$i.json ] && { f=$B/$st/$i.json; break; }; done
  [ -n "$f" ] || { echo "$i: not in failed, external or done"; continue; }
  [ -d $B/out/$i ] && mv $B/out/$i $B/out/$i.old$(date +%s)
  rm -f $B/collected/$i
  python3 - "$f" "$B/todo/$i.json" <<'PY'
import json,sys
t=json.load(open(sys.argv[1]))
for k in ("started","finished","exit_code","minutes","worker","gpu_name","requeued_orphan"): t.pop(k,None)
json.dump(t,open(sys.argv[2]+".tmp","w"),indent=1)
import os; os.replace(sys.argv[2]+".tmp",sys.argv[2])
PY
  rm -f "$f"; echo "$i: requeued with its own code"
done
