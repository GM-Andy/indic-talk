#!/bin/bash
# Read-only: spec JSON (env, script, code) of tasks in any state, for the ids given.
B=/scratch/tanmay.mohan.ug24/hpcq/backlog
for t in "$@"; do for s in failed done running todo external; do f=$B/$s/$t.json; [ -f $f ] && { echo "#### $t ($s)"; cut -c1-300 $f | head -60; }; done; done
for t in "$@"; do echo "#### snapshot of $t"; c=$(python3 -c "
import json,glob
for s in ('failed','done','running','todo','external'):
    try: print(json.load(open('$B/%s/$t.json'%s)).get('code','')); break
    except Exception: pass"); ls $c 2>/dev/null | head; grep -n "open(out_csv" $c/factorsync/eval_harness.py 2>/dev/null; sed -n 28,34p $c/hpc_next/87_articsync_extract.sbatch 2>/dev/null; done
