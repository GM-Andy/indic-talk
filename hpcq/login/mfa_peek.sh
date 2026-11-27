#!/bin/bash
# Read-only: last 120 lines of the bk-design-mfa logs and counts of MFA corpus files per language.
B=/scratch/tanmay.mohan.ug24/hpcq/backlog; W=/scratch/tanmay.mohan.ug24/indicsync_v2
ls -la $B/failed/bk-design-mfa.json $B/out/bk-design-mfa* 2>&1 | head -20
for f in $B/out/bk-design-mfa/task.log $B/out/bk-design-mfa/*.log $B/runs/bk-design-mfa*/slurm-*.log; do [ -f "$f" ] && { echo "######## $f"; tail -n 120 "$f" | cut -c1-400; }; done
python3 - <<'PY'
import json,glob
for f in glob.glob('/scratch/tanmay.mohan.ug24/hpcq/backlog/failed/bk-design-mfa.json'):
    d=json.load(open(f)); print({k:d.get(k) for k in ('exit_code','worker','started','finished','gpu_name')})
PY
echo "######## corpus"
for d in $W/design_mfa_corpus $W/design/mfa_corpus $W/design_mfa*; do [ -d "$d" ] || continue; echo "$d"
  for l in $(ls $d | head -20); do echo "$l: lab=$(find $d/$l -name '*.lab' 2>/dev/null|wc -l) wav=$(find $d/$l -name '*.wav' 2>/dev/null|wc -l) TextGrid=$(find $d/$l -name '*.TextGrid' 2>/dev/null|wc -l)"; done
  echo "total lab=$(find $d -name '*.lab'|wc -l) TextGrid=$(find $d -name '*.TextGrid'|wc -l)"; done
