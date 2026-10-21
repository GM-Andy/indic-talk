#!/bin/bash
# lipaudit: kind=login
# lipaudit: after=j009-bench-stablesync
#SBATCH --time=04:00:00
# Download the first 900 selected TalkVid clips (Hindi and English interleaved) from YouTube.
# Resumable: later jobs (j004-talkvid-download-2, ...) continue where this stops.
set -euo pipefail
source @ENV@
OUT=@RUN@; mkdir -p "$OUT"
COOKIES=""; [[ -f "$HOME/.lipaudit/youtube_cookies.txt" ]] && COOKIES="$HOME/.lipaudit/youtube_cookies.txt"
python scripts/prep_talkvid_youtube.py --clips-json @WORK@/data/talkvid_clips.json \
  --dest @WORK@/data/talkvid_yt --manifest @WORK@/data/talkvid_yt.csv --limit 900 --sleep 2 \
  ${COOKIES:+--cookies "$COOKIES"} | tee "$OUT/download_summary.txt"
python - <<'EOF' >> "$OUT/download_summary.txt"
import csv, collections
rows = list(csv.DictReader(open("@WORK@/data/talkvid_yt.csv")))
print("on disk by language:", dict(collections.Counter(r["language"] for r in rows)))
EOF
tail -n 50 @WORK@/data/talkvid_yt.csv.download_log.jsonl > "$OUT/download_log_tail.jsonl"
