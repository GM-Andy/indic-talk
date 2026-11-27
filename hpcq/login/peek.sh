#!/bin/bash
# Read-only debugging: for each path argument, show ls, and head/tail for files (CSV error columns
# summarised). Paths must be under /scratch. Usage: peek.sh PATH [PATH ...]
for p in "$@"; do
  case $p in /scratch/*) ;; *) echo "skip $p (not under /scratch)"; continue ;; esac
  echo "################ $p"
  if [ -d "$p" ]; then ls -la "$p" | head -40; echo "entries: $(ls "$p" | wc -l)"
  elif [ -f "$p" ]; then ls -la "$p"; head -n 5 "$p" | cut -c1-400; echo "..."; tail -n 5 "$p" | cut -c1-400
    case $p in *.csv) python3 - "$p" <<'PY'
import csv, sys, collections
r = list(csv.DictReader(open(sys.argv[1])))
c = collections.Counter(x.get("error", "") for x in r)
print("rows", len(r), "error values:", c.most_common(6))
PY
    esac
  else echo "missing"; fi
done
