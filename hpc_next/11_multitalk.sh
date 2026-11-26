#!/usr/bin/env bash
# Step 2 replication set: fetch MultiTalk (KAIST / POSTECH, Interspeech 2024) metadata
# and download N_PER_LANG (127) test clips each of en, ja, zh and hi plus an equal-N
# fine-tune set (TRAIN_LANGS, default en,ja), exact MultiTalk segments, with the same
# yt-dlp settings as 01_download.sh. There is no Korean in MultiTalk (20 languages:
# no ko), so ko is skipped and said so in RUNLOG. Run on the login node.
# Writes results/multitalk_clips.csv (same columns as team_per_clip.csv, blanks where
# unknown) and clips into $WORK/clips. Then run 06 to 10 with:
#   CLIP_SET=multitalk CLIP_TABLE=results/multitalk_clips.csv ...
set -uo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
WORK=${WORK:-/scratch/$USER/indicsync_v2}
CLIPS_DIR=${CLIPS_DIR:-$WORK/clips}
RESULTS=${RESULTS:-$HERE/results}
N_PAR=${N_PAR:-6}
N_PER_LANG=${N_PER_LANG:-127}
YTDL=${YTDL:-yt-dlp}
META=$WORK/multitalk
LICENCE_URL="https://github.com/postech-ami/MultiTalk#agreement"
mkdir -p "$META" "$CLIPS_DIR" "$RESULTS"

# The paper links kaist-ami/MultiTalk; the dataset currently lives at postech-ami.
# Already-fetched metadata is reused; curl has a timeout so a stalled fetch cannot hang.
for lang in english japanese mandarin hindi; do
    [ -s "$META/$lang.json" ] && continue
    for org in postech-ami kaist-ami; do
        base="https://raw.githubusercontent.com/$org/MultiTalk/main/MultiTalk_dataset/annotations"
        curl -fsSL --max-time 120 "$base/$lang.json" -o "$META/$lang.json" && break
    done
    [ -s "$META/$lang.json" ] || echo "FAILED metadata: $lang"
done
[ -s "$META/english.json" ] || { echo "MultiTalk metadata unreachable. Record this in RUNLOG and skip."; exit 1; }

# Test set (N_PER_LANG per language, matching TalkVid) and fine-tune set (equal N per
# language), split by YouTube video. See 11_multitalk_split.py.
python "$HERE/11_multitalk_split.py" "$META" "$RESULTS/multitalk_clips.csv" \
    "$RESULTS/multitalk_train.csv" "$N_PER_LANG" || exit 1

FAIL=$RESULTS/multitalk_download_failures.csv
: > "$FAIL"
export CLIPS_DIR FAIL YTDL YTCOOKIES="${YTCOOKIES:-}"
download_one() {
    uid=$1 url=$2 start=$3 end=$4 dest=${5:-$CLIPS_DIR}
    out="$dest/$uid.mp4"
    [ -s "$out" ] && [ "$(stat -c%s "$out" 2>/dev/null || echo 0)" -gt 10000 ] && return 0
    cmd=("$YTDL" -q --no-warnings)
    [ -n "$YTCOOKIES" ] && cmd+=(--cookies "$YTCOOKIES")
    cmd+=(--extractor-args youtube:player_client=android -f "b[height<=480]/b"
          --download-sections "*${start}-${end}" --force-keyframes-at-cuts -o "$out" "$url")
    err=$(timeout 150 "${cmd[@]}" 2>&1)
    if [ -s "$out" ] && [ "$(stat -c%s "$out" 2>/dev/null || echo 0)" -gt 10000 ]; then
        echo "ok $uid"
    else
        printf '%s,%s,"%s"\n' "$uid" "$url" "$(echo "$err" | tr '\n' ' ' | tr -d '"' | cut -c1-200)" >> "$FAIL"
        echo "FAIL $uid"
    fi
}
export -f download_one

TRAIN_LANGS=${TRAIN_LANGS:-en,ja}
mkdir -p "$WORK/mt_train/clips"
python - "$RESULTS/multitalk_clips.csv" "$RESULTS/multitalk_train.csv" "$TRAIN_LANGS" \
    "$CLIPS_DIR" "$WORK/mt_train/clips" <<'PY' > "$WORK/multitalk/list.tsv"
import csv, sys
test, train, langs, d_test, d_train = sys.argv[1:6]
for path, dest, keep in ((test, d_test, None), (train, d_train, set(langs.split(",")))):
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if keep is None or r["group"] in keep:
                print(f"{r['uid']}\t{r['url']}\t{r['seg_start']}\t{r['seg_end']}\t{dest}")
PY
echo "clips to download: $(wc -l < "$WORK/multitalk/list.tsv")"
xargs -r -P "$N_PAR" -L1 bash -c 'download_one "$@"' _ < "$WORK/multitalk/list.tsv"
echo "on disk: test $(find "$CLIPS_DIR" -name 'mt_*.mp4' -size +10k | wc -l), train $(find "$WORK/mt_train/clips" -name 'mt_*.mp4' -size +10k | wc -l) | failed: $(wc -l < "$FAIL")"

# Licence and provenance note, as required before using the replication set.
{
    echo ""
    echo "## MultiTalk replication set ($(date -u +%Y-%m-%dT%H:%MZ))"
    echo "- Licence text: $LICENCE_URL (section 'Agreement': non-commercial research only,"
    echo "  no redistribution of videos). We download from the original YouTube links for"
    echo "  internal research use and do not redistribute or commit any video."
    echo "- Metadata: $META/*.json; clip table: $RESULTS/multitalk_clips.csv"
    echo "- Korean: not in MultiTalk (20 languages, no ko). en, ja, zh and hi are replicated."
    echo "- Download failures: $FAIL"
} >> "$RESULTS/RUNLOG.md"

cat <<EOF
MultiTalk done. Next, with CLIP_SET=multitalk and CLIP_TABLE=$RESULTS/multitalk_clips.csv:
  sbatch 06_preprocess.sbatch
  sbatch --array=0-7 07_interventions.sbatch
  MAX_PER_LANG=30 sbatch 08_judges.sbatch
  python 05_analyse.py --multitalk
EOF
