#!/bin/bash
# Read-only: distribution of (pred - true) class for released Synchformer on the LRS3 Synchformer protocol, overall
# and by true offset sign.
R=${WORK:-/scratch/$USER/indicsync_v2}/articsync_v3/results_phasesync/lrs3sf/lrs3sf_released_clips.csv
python3 - "$R" <<'PY'
import csv, sys, collections
rows = list(csv.DictReader(open(sys.argv[1])))
for m in sorted({r["model"] for r in rows}):
    rs = [r for r in rows if r["model"] == m]
    d = collections.Counter(int(r["pred"]) - int(r["true"]) for r in rs)
    print(m, len(rs), "pred-true:", sorted(d.items()))
    for t in sorted({int(r["true"]) for r in rs}):
        s = [r for r in rs if int(r["true"]) == t]
        print(f"  true={t:2d} n={len(s):4d} exact={sum(int(r['pred'])==t for r in s)/len(s):.2f} mean(pred-true)={sum(int(r['pred'])-t for r in s)/len(s):+.2f}")
PY
