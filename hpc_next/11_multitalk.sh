#!/usr/bin/env bash
# Step 2 replication set: fetch MultiTalk (KAIST / POSTECH, Interspeech 2024) metadata
# and download up to 150 clips each of en, ja and zh, 8 s segments, with the same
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
N_PER_LANG=${N_PER_LANG:-150}
YTDL=${YTDL:-yt-dlp}
META=$WORK/multitalk
LICENCE_URL="https://github.com/postech-ami/MultiTalk#agreement"
mkdir -p "$META" "$CLIPS_DIR" "$RESULTS"

# The paper links kaist-ami/MultiTalk; the dataset currently lives at postech-ami.
for org in postech-ami kaist-ami; do
    base="https://raw.githubusercontent.com/$org/MultiTalk/main/MultiTalk_dataset/annotations"
    if curl -fsSL "$base/english.json" -o "$META/english.json"; then
        echo "annotations from $org"; break
    fi
done
for lang in japanese mandarin; do
    curl -fsSL "$base/$lang.json" -o "$META/$lang.json" || echo "FAILED metadata: $lang"
done
[ -s "$META/english.json" ] || { echo "MultiTalk metadata unreachable. Record this in RUNLOG and skip."; exit 1; }

python - "$META" "$RESULTS/multitalk_clips.csv" "$N_PER_LANG" <<'PY'
import json, sys
from pathlib import Path
import csv, random
meta, out, n = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
LANGS = {"english": ("en", "English"), "japanese": ("ja", "Japanese"), "mandarin": ("zh", "Chinese")}
COLS = ["clip_id", "uid", "language", "group", "speaker_id", "LSE-C", "LSE-D", "offset",
        "offset_rel", "rejected", "rejected_raw_offsets", "annotation", "annotation_note",
        "annotation_id", "in_annotation_random_sample", "url", "seg_start", "seg_end", "fps",
        "gender", "age", "ethnicity", "category", "dover", "face_size_rel", "speech_frac",
        "yt_start", "yt_end"]
random.seed(0)
rows = []
for name, (grp, full) in LANGS.items():
    p = meta / f"{name}.json"
    if not p.exists():
        print("no metadata for", name)
        continue
    d = json.loads(p.read_text())
    keys = sorted(d)
    random.shuffle(keys)
    picked = 0
    for k in keys:
        v = d[k]
        start, end = float(v["duration"]["start_sec"]), float(v["duration"]["end_sec"])
        if end - start < 2.0:            # too short to give a usable 8 s window
            continue
        rows.append(dict(clip_id=k, uid=f"mt_{grp}_{k}", language=full, group=grp,
                         speaker_id=v["youtube_id"], annotation="",
                         url=f"https://www.youtube.com/watch?v={v['youtube_id']}",
                         seg_start=round(start, 2), seg_end=round(start + 8.0, 2),
                         yt_start=start, yt_end=end, rejected=False))
        picked += 1
        if picked >= n:
            break
    print(f"{full}: {picked}")
if not rows:
    sys.exit("no MultiTalk rows built")
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=COLS)
    w.writeheader()
    for r in rows:
        w.writerow({c: r.get(c, "") for c in COLS})
print("wrote", out, len(rows), "clips")
PY

FAIL=$RESULTS/multitalk_download_failures.csv
: > "$FAIL"
export CLIPS_DIR FAIL YTDL YTCOOKIES="${YTCOOKIES:-}"
download_one() {
    uid=$1 url=$2 start=$3 end=$4
    out="$CLIPS_DIR/$uid.mp4"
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

python - "$RESULTS/multitalk_clips.csv" <<'PY' > "$WORK/multitalk/list.tsv"
import csv, sys
with open(sys.argv[1], newline="") as f:
    for r in csv.DictReader(f):
        print(f"{r['uid']}\t{r['url']}\t{r['seg_start']}\t{r['seg_end']}")
PY
echo "clips to download: $(wc -l < "$WORK/multitalk/list.tsv")"
xargs -r -P "$N_PAR" -L1 bash -c 'download_one "$@"' _ < "$WORK/multitalk/list.tsv"
echo "on disk: $(find "$CLIPS_DIR" -name 'mt_*.mp4' -size +10k | wc -l) | failed: $(wc -l < "$FAIL")"

# Licence and provenance note, as required before using the replication set.
{
    echo ""
    echo "## MultiTalk replication set ($(date -u +%Y-%m-%dT%H:%MZ))"
    echo "- Licence text: $LICENCE_URL (section 'Agreement': non-commercial research only,"
    echo "  no redistribution of videos). We download from the original YouTube links for"
    echo "  internal research use and do not redistribute or commit any video."
    echo "- Metadata: $META/*.json; clip table: $RESULTS/multitalk_clips.csv"
    echo "- Korean: not in MultiTalk (20 languages, no ko). Only en, ja and zh are replicated."
    echo "- Download failures: $FAIL"
} >> "$RESULTS/RUNLOG.md"

cat <<EOF
MultiTalk done. Next, with CLIP_SET=multitalk and CLIP_TABLE=$RESULTS/multitalk_clips.csv:
  sbatch 06_preprocess.sbatch
  sbatch --array=0-7 07_interventions.sbatch
  MAX_PER_LANG=30 sbatch 08_judges.sbatch
  python 05_analyse.py --multitalk
EOF
