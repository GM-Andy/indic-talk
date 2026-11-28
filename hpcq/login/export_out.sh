#!/bin/bash
# Login node: copy small text outputs of named backlog tasks into HPCQ_OUT (for when the CPU queue is busy).
# Usage: export_out.sh id1 [id2 ...]   Copies BACKLOG/out/<id>/ files ending in csv/json/md/log/txt under 4.9 MB;
# larger CSVs are split into about 3.9 MB parts that repeat the header.
set -u
B=${BACKLOG:-/scratch/$USER/hpcq/backlog}; OUT=${HPCQ_OUT:-.}
for i in "$@"; do
  [ -d "$B/out/$i" ] || { echo "missing $i"; continue; }
  (cd "$B/out/$i" && find . -type f \( -name '*.csv' -o -name '*.json' -o -name '*.md' -o -name '*.log' -o -name '*.txt' \)) | while read -r f; do
    d="$OUT/$i/$(dirname "$f")"; mkdir -p "$d"; p="$B/out/$i/$f"; sz=$(stat -c %s "$p")
    if [ "$sz" -le 4900000 ]; then cp "$p" "$d/"
    elif [[ "$f" == *.csv ]]; then
      head -1 "$p" > "$d/.hdr"; tail -n +2 "$p" | split -C 3900000 -d -a 2 - "$d/$(basename "$f" .csv).part"
      for q in "$d/$(basename "$f" .csv)".part??; do cat "$d/.hdr" "$q" > "$q.csv"; rm "$q"; done; rm "$d/.hdr"
    fi
  done
  echo "$i $(du -sh "$OUT/$i" | cut -f1)"
done
