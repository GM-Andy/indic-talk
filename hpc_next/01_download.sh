#!/usr/bin/env bash
# Download the 8 s segments for the main-set clips into /scratch/$USER/indicsync_v2/clips/.
# Clip selection is common.select_clips (group in en/ja/ko/zh/hi, annotation not N/U).
# Uses the exact yt-dlp android-client recipe from ../articulation/run_articulation.py.
# Run where YouTube is reachable (login node, or a compute job if 00_check showed internet).
# Needs the conda env from 02_env.sh: `conda activate indicsync2` first.
# Resumable: existing files >10 KB are skipped; yt-dlp itself resumes .part downloads.
set -uo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
CLIPS_DIR=${CLIPS_DIR:-/scratch/$USER/indicsync_v2/clips}
CLIP_TABLE=${CLIP_TABLE:-$HERE/../team_per_clip.csv}
N_PAR=${N_PAR:-6}
FAIL_CSV=${FAIL_CSV:-/scratch/$USER/indicsync_v2/download_failures.csv}
YTDL=${YTDL:-yt-dlp}

mkdir -p "$CLIPS_DIR"
LIST=$(mktemp)

CLIP_TABLE="$CLIP_TABLE" python - "$HERE" > "$LIST" <<'EOF'
import sys
sys.path.insert(0, sys.argv[1])
from common import select_clips
for r in select_clips(require_file=False).itertuples():
    print(f"{r.uid}\t{r.url}\t{float(r.seg_start):.2f}\t{float(r.seg_end):.2f}")
EOF
echo "clips to have on disk: $(wc -l < "$LIST")"

export CLIPS_DIR FAIL_CSV YTDL YTCOOKIES="${YTCOOKIES:-}"

download_one() {
    uid=$1 url=$2 start=$3 end=$4
    out="$CLIPS_DIR/$uid.mp4"
    if [ -s "$out" ] && [ "$(stat -c%s "$out" 2>/dev/null || echo 0)" -gt 10000 ]; then
        return 0
    fi
    # android client avoids YouTube's anonymous "not a bot" block (checked 7 Nov 2026)
    cmd=("$YTDL" -q --no-warnings)
    [ -n "$YTCOOKIES" ] && cmd+=(--cookies "$YTCOOKIES")   # cookies.txt from a logged-in browser
    cmd+=(--extractor-args youtube:player_client=android -f "b[height<=480]/b"
          --download-sections "*${start}-${end}" --force-keyframes-at-cuts -o "$out" "$url")
    err=$(timeout 150 "${cmd[@]}" 2>&1)
    if [ -s "$out" ] && [ "$(stat -c%s "$out" 2>/dev/null || echo 0)" -gt 10000 ]; then
        echo "ok $uid"
    else
        msg=$(echo "$err" | tr '\n' ' ' | tr -d '"' | cut -c1-200)
        printf '%s,%s,"%s"\n' "$uid" "$url" "$msg" >> "$FAIL_CSV"
        echo "FAIL $uid"
    fi
    return 0
}
export -f download_one

# Fresh failure log per run: already-downloaded clips are skipped, so this lists
# exactly the clips still missing after this run.
: > "$FAIL_CSV"
xargs -r -P "$N_PAR" -L1 bash -c 'download_one "$@"' _ < "$LIST"
rm -f "$LIST"

echo "mp4 files now in $CLIPS_DIR: $(find "$CLIPS_DIR" -name '*.mp4' -size +10k | wc -l)"
echo "still failing: $(wc -l < "$FAIL_CSV") (see $FAIL_CSV; re-run this script to retry)"
