#!/bin/bash
# Login node (has internet): download the English ID-LoRA TalkVid training clips for the
# end-to-end SyncNet fine-tune (research/fix/PREREG_E2E.md) from Hugging Face into
# $WORK/fix/train_raw/<uid>.mp4. Public dataset, no token. About 3 MB per clip, 2,766 clips
# ~8 GB on scratch. Resumable. Writes DONE once every clip is on disk or listed as failed.
# Env: WORK (default tanmay's), N_PAR (8), LIMIT (0 = all).
set -uo pipefail
WORK=${WORK:-/scratch/tanmay.mohan.ug24/indicsync_v2}
CODE=${HPCQ_CODE:-$(cd "$(dirname "$0")/../.." && pwd)}
MAN=${MAN:-$CODE/fix/manifest_train.csv}
OUTD=$WORK/fix/train_raw FAIL=$WORK/fix/train_raw_failures.csv
mkdir -p "$OUTD"; : > "$FAIL"
N_PAR=${N_PAR:-8} LIMIT=${LIMIT:-0}
LIST=$WORK/fix/train_list.tsv
python3 - "$MAN" "$LIMIT" > "$LIST" <<'PY'
import csv, sys
lim = int(sys.argv[2])
for i, r in enumerate(csv.DictReader(open(sys.argv[1]))):
    if lim and i >= lim:
        break
    print(r["uid"] + "\t" + r["url"])
PY
echo "clips listed: $(wc -l < "$LIST")"
export OUTD FAIL
one() {
  out=$OUTD/$1.mp4; [ -s "$out" ] && return 0
  if curl -sSfL --retry 3 --max-time 300 -o "$out.part" "$2" && [ -s "$out.part" ]; then mv "$out.part" "$out"; echo ok
  else rm -f "$out.part"; echo "$1" >> "$FAIL"; echo FAIL; fi
}
export -f one
xargs -r -P "$N_PAR" -L1 bash -c 'one "$0" "$1"' < "$LIST" | sort | uniq -c
n_list=$(wc -l < "$LIST"); n_disk=$(ls "$OUTD"/*.mp4 2>/dev/null | wc -l); n_fail=$(wc -l < "$FAIL")
echo "on disk $n_disk, failed $n_fail, listed $n_list; $(du -sh "$OUTD" | cut -f1)"
[ $((n_disk + n_fail)) -ge "$n_list" ] && date > "$OUTD/DONE" && echo "DONE marker written"
