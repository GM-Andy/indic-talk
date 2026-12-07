#!/bin/bash
# Read-only: print selected columns of CSV files under /scratch. Usage: csv_cols.sh COL1,COL2,.. FILE [FILE ..]
# Missing columns are skipped; numbers are rounded to 3 decimals.
cols=$1; shift
for f in "$@"; do
  case $f in /scratch/*) ;; *) echo "skip $f (not under /scratch)"; continue ;; esac
  case $f in *..*) echo "skip $f (no ..)"; continue ;; esac
  echo "################ $f"
  python3 - "$cols" "$f" <<'PY'
import csv, sys
cols = sys.argv[1].split(",")
r = list(csv.DictReader(open(sys.argv[2])))
cols = [c for c in cols if r and c in r[0]]
def fmt(v):
    try: return f"{float(v):.3f}"
    except ValueError: return v
print(",".join(cols))
for x in r: print(",".join(fmt(x[c]) for c in cols))
PY
done
