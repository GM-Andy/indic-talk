#!/bin/bash
# Login node, read-only: ship only the small summary files of the named backlog tasks (no per-clip CSVs).
# Usage: ship_small.sh TASK_ID [TASK_ID ...]
B=${BACKLOG:-/scratch/$USER/hpcq/backlog}
for i in "$@"; do
  case $i in *[!A-Za-z0-9._-]*) echo "skip $i"; continue ;; esac
  mkdir -p "$HPCQ_OUT/$i"
  for f in "$B/out/$i"/*.csv "$B/out/$i"/*.log "$B/out/$i"/*.json; do
    [ -f "$f" ] || continue
    case $(basename "$f") in clip_scores_*) continue ;; esac
    [ "$(stat -c %s "$f")" -lt 4000000 ] && cp "$f" "$HPCQ_OUT/$i/"
  done
  ls "$HPCQ_OUT/$i"
done
