#!/bin/bash
# Login node: look for VoxBlink2 annotations already on scratch (vb2_meta, asr_res), list sizes.
set -uo pipefail
for d in /scratch/tanmay.mohan.ug24 /scratch/rohan.gupta.ug24; do
  find "$d" -maxdepth 5 \( -iname '*vb2_meta*' -o -iname 'asr_res*' -o -iname 'meta' -path '*vb*' \) 2>/dev/null | head -20
done | while read p; do du -sh "$p" 2>/dev/null; done
ls /scratch/tanmay.mohan.ug24/indicsync_v2/vb2 2>/dev/null
