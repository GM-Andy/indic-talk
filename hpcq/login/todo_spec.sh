#!/bin/bash
# Read-only: spec of todo tasks given as arguments (default: bk-int-synch-excl), plus worker files.
B=/scratch/tanmay.mohan.ug24/hpcq/backlog
for t in "${@:-bk-int-synch-excl}"; do echo "#### $t"; cat $B/todo/$t.json 2>/dev/null | cut -c1-400; done
echo "#### workers"; for f in $B/workers/*; do echo "$f"; cut -c1-300 $f | head -12; done 2>/dev/null | head -80
squeue -u $USER -o "%i %P %T %M %l %C %b" 2>/dev/null | head -40
