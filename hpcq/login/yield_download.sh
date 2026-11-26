#!/bin/bash
# Login node (has internet): download the filter-yield sample (hpc_next/results_hpc/yield_sample.csv)
# as 8 s segments, then normalise to 25 fps, 16 kHz mono (what replication/rep_judges.py expects).
# yt-dlp android-client recipe from hpc_next/01_download.sh. Resumable. Videos stay on scratch.
# Env: WORK (default tanmay's), N_PAR (6), LIMIT (0 = all; else first N per language),
#      CONVERT (1; 0 = download raw only and leave the 25 fps conversion to hpcq/jobs/yield_convert.sbatch).
set -uo pipefail
WORK=${WORK:-/scratch/tanmay.mohan.ug24/indicsync_v2}
CODE=${HPCQ_CODE:-$(cd "$(dirname "$0")/../.." && pwd)}
OUTD=$WORK/yield_clips RAW=$WORK/yield_raw; mkdir -p "$OUTD" "$RAW" "$WORK/bin"
export PATH=$WORK/bin:$WORK/envs/indicsync2/bin:$PATH XDG_CACHE_HOME=$WORK/cache/xdg
N_PAR=${N_PAR:-6} LIMIT=${LIMIT:-0} CONVERT=${CONVERT:-1}
if ! command -v ffmpeg >/dev/null; then
  echo "fetching static ffmpeg"
  curl -sSL -o "$WORK/ffmpeg.tar.xz" https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz \
    && tar -xJf "$WORK/ffmpeg.tar.xz" -C "$WORK" && cp "$WORK"/ffmpeg-*-amd64-static/ffmpeg "$WORK"/ffmpeg-*-amd64-static/ffprobe "$WORK/bin/"
fi
if ! command -v yt-dlp >/dev/null; then
  echo "fetching yt-dlp"; curl -sSL -o "$WORK/bin/yt-dlp" https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp_linux && chmod +x "$WORK/bin/yt-dlp"
fi
ffmpeg -version | head -1; yt-dlp --version
LIST=$WORK/yield_list.tsv
python3 - "$CODE/hpc_next/results_hpc/yield_sample.csv" "$LIMIT" > "$LIST" <<'PY'
import csv, sys
lim, seen = int(sys.argv[2]), {}
for r in csv.DictReader(open(sys.argv[1])):
    seen[r["lang"]] = seen.get(r["lang"], 0) + 1
    if lim and seen[r["lang"]] > lim:
        continue
    print("\t".join([r["uid"], r["url"], r["seg_start"], r["seg_end"]]))
PY
echo "clips listed: $(wc -l < "$LIST")"
export OUTD RAW CONVERT FAIL=$WORK/yield_failures.csv
one() {
  uid=$1 url=$2 s=$3 e=$4; out=$OUTD/$uid.mp4; raw=$RAW/$uid.mp4
  [ -s "$out" ] && return 0
  [ "$CONVERT" = 0 ] && [ -s "$raw" ] && return 0
  if [ ! -s "$raw" ]; then
    err=$(timeout 150 yt-dlp -q --no-warnings --extractor-args youtube:player_client=android -f "b[height<=480]/b" \
          --download-sections "*${s}-${e}" --force-keyframes-at-cuts -o "$raw" "$url" 2>&1)
  fi
  if [ "$CONVERT" = 0 ]; then
    if [ -s "$raw" ]; then echo "ok $uid"; else printf '%s,"%s"\n' "$uid" "$(echo "$err" | tr '\n"' '  ' | cut -c1-200)" >> "$FAIL"; echo "FAIL $uid"; fi
    return 0
  fi
  if [ -s "$raw" ] && ffmpeg -v error -y -i "$raw" -r 25 -c:v libx264 -crf 18 -preset veryfast -ac 1 -ar 16000 -c:a aac "$out.tmp.mp4" \
       && mv "$out.tmp.mp4" "$out"; then echo "ok $uid"
  else printf '%s,"%s"\n' "$uid" "$(echo "${err:-ffmpeg failed}" | tr '\n"' '  ' | cut -c1-200)" >> "$FAIL"; echo "FAIL $uid"; rm -f "$out.tmp.mp4"; fi
}
export -f one
: > "$FAIL"
xargs -r -P "$N_PAR" -L1 bash -c 'one "$0" "$1" "$2" "$3"' < "$LIST" | awk '{c[$1]++} END {for (k in c) print k, c[k]}'
echo "raw on disk: $(ls "$RAW"/*.mp4 2>/dev/null | wc -l); converted: $(ls "$OUTD"/*.mp4 2>/dev/null | wc -l)"
echo "failures: $(wc -l < "$FAIL")"; cut -d, -f2- "$FAIL" | sort | uniq -c | sort -rn | head -5
python3 - "$CODE/hpc_next/results_hpc/yield_sample.csv" "$OUTD" <<'PY'
import csv, os, sys, collections
c, t = collections.Counter(), collections.Counter()
for r in csv.DictReader(open(sys.argv[1])):
    t[r["lang"]] += 1; c[r["lang"]] += os.path.exists(f"{sys.argv[2]}/{r['uid']}.mp4")
print({k: f"{c[k]}/{t[k]}" for k in sorted(t)})
PY
