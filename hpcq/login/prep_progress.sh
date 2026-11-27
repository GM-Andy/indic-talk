#!/bin/bash
# Read-only: progress of bk-course-prep-1 (crops done vs expected) and its log tail.
B=/scratch/tanmay.mohan.ug24/hpcq/backlog; W=/scratch/tanmay.mohan.ug24/indicsync_v2
ls -l $B/running/bk-course-prep-1.json; ls $B/out/bk-course-prep-1 2>/dev/null | head
echo "train_raw mp4: $(ls $W/fix/train_raw/*.mp4 2>/dev/null | wc -l)"
for d in $W/fix/train_crops $W/fix/crops $W/fix/train_raw/crops; do [ -d $d ] && echo "$d: $(ls $d | wc -l) files, newest: $(ls -t $d | head -1)"; done
ls -lt $W/fix | head -8
tail -n 5 $B/out/bk-course-prep-1/*.log $B/runs/bk-course-prep-1* 2>/dev/null | tail -15
date
