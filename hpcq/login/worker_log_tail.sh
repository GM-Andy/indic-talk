#!/bin/bash
# Read-only: todo dir, and the last lines of the newest CPU worker logs.
B=/scratch/tanmay.mohan.ug24/hpcq/backlog
ls -la --time-style=full-iso $B/todo | head; date
for j in 18240 18241 18330 18084; do f=$(ls -t $B/../*/*$j* $HOME/*$j*.out $B/../logs/*$j* 2>/dev/null | head -1); echo "## $j $f"; [ -n "$f" ] && tail -8 "$f"; done
find /scratch/tanmay.mohan.ug24/hpcq -name "*18240*" 2>/dev/null | head -3
