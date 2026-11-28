#!/bin/bash
# Read-only: count mt_*.mp4 (>10 kB) in the usual places and test whether this node reaches YouTube.
for d in /scratch/tanmay.mohan.ug24/indicsync_v2/clips /scratch/tanmay.mohan.ug24/indicsync_v2/mt_train /scratch/tanmay.mohan.ug24/indicsync_v2/mt_train/clips \
         /scratch/rohan.gupta.ug24/indicsync_v2/clips /scratch/rohan.gupta.ug24/indicsync_v2/mt_train /scratch/rohan.gupta.ug24/indicsync_v2/mt_train/clips; do
  if [ -d "$d" ]; then echo "$d: $(find "$d" -maxdepth 2 -name 'mt_*.mp4' -size +10k 2>/dev/null | wc -l) mt_*.mp4 >10kB, $(ls "$d" | wc -l) entries"; else echo "$d: missing"; fi
done
find /scratch/tanmay.mohan.ug24 /scratch/rohan.gupta.ug24 -maxdepth 3 -type d -name 'mt_train*' 2>/dev/null | head
echo "== youtube reachability"
curl -sS -m 15 -o /dev/null -w "youtube http %{http_code}\n" https://www.youtube.com 2>&1 | tail -1
W=/scratch/tanmay.mohan.ug24/indicsync_v2; ls $W/bin 2>/dev/null | head; ls $W/cookies* $W/*cookie* 2>/dev/null | head -3
