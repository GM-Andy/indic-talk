#!/bin/bash
# Login node: download the training-language pilot's VoxBlink2 utterances (research/langpilot/PREREG.md).
# First run copies the private selection (langpilot/data/utts.csv, tracks.npz; present only on the
# hpc-queue code branch, never on GitHub) to $WORK/langpilot/sel. Raw clips stay in $WORK/langpilot/raw.
# Env: MARK_DONE=1 (only write raw/DL_DONE, which releases the crop tasks), SHARD (i/k, default 0/1), N_PAR (2), YTDLP_SLEEP_MIN/MAX (4/10), STOP_AFTER (5), LIMIT_VIDEOS (0 = all).
set -uo pipefail
WORK=${WORK:-/scratch/tanmay.mohan.ug24/indicsync_v2}
CODE=${HPCQ_CODE:-$(cd "$(dirname "$0")/../.." && pwd)}
LP=$WORK/langpilot; OUT=${HPCQ_OUT:-$LP/out}; SELD=$LP/${SEL:-sel}; DATA=${DATA:-data}
mkdir -p "$SELD" "$LP/raw" "$OUT" "$WORK/bin"   # confirmation: SEL=sel_c DATA=data_c
export PATH=$WORK/bin:$WORK/envs/indicsync2/bin:$PATH XDG_CACHE_HOME=$WORK/cache/xdg
export YT_ANDROID=1 YTDLP_SLEEP_MIN=${YTDLP_SLEEP_MIN:-4} YTDLP_SLEEP_MAX=${YTDLP_SLEEP_MAX:-10} STOP_AFTER=${STOP_AFTER:-5}
for f in utts.csv tracks.npz; do
  [ -s "$CODE/langpilot/$DATA/$f" ] && ! cmp -s "$CODE/langpilot/$DATA/$f" "$SELD/$f" && cp "$CODE/langpilot/$DATA/$f" "$SELD/$f" && echo "copied $f"
done
[ -s "$SELD/utts.csv" ] || { echo "no selection at $SELD" >&2; exit 4; }
# standalone yt-dlp release of our own (the venv's pip copy is old and cannot self-update)
mkdir -p "$LP/bin"; export YTDLP=$LP/bin/yt-dlp
[ -x "$YTDLP" ] || { curl -sSL -o "$YTDLP" https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp_linux && chmod +x "$YTDLP"; }
[ "${YTDLP_UPDATE:-0}" = 1 ] && "$YTDLP" -U 2>&1 | tail -1
"$YTDLP" --version; ffmpeg -version | head -1
U=$SELD/utts.csv
if [ "${LIMIT_VIDEOS:-0}" != 0 ]; then   # smoke: first N videos of the download order only
  python3 - "$U" "$LIMIT_VIDEOS" "$SELD/utts_smoke.csv" <<'PY'
import csv, random, sys
rows = list(csv.DictReader(open(sys.argv[1]))); n = int(sys.argv[2])
v = sorted({r["youtube_id"] for r in rows if r["lang"] == "ja"}); random.Random(0).shuffle(v)
ve = sorted({r["youtube_id"] for r in rows if r["lang"] == "en" and r["role"] == "train"}); random.Random(0).shuffle(ve)
keep = set(v[:n]) | set(ve[:n])
w = csv.DictWriter(open(sys.argv[3], "w", newline=""), fieldnames=list(rows[0])); w.writeheader()
w.writerows(r for r in rows if r["youtube_id"] in keep)
PY
  U=$SELD/utts_smoke.csv
fi
if [ "${MARK_DONE:-0}" = 1 ]; then rc=0; touch "$LP/raw/DL_DONE"; echo "marked downloads done"
else python3 "$CODE/langpilot/download.py" "$U" "$LP/raw" "${SHARD:-0/1}" "${N_PAR:-2}"; rc=$?; fi
python3 - "$SELD/utts.csv" "$LP/raw" <<'PY' | tee "$OUT/download_summary.txt"
import csv, glob, collections, sys
rows = {r["uid"]: r for r in csv.DictReader(open(sys.argv[1]))}
st = {}
for f in glob.glob(sys.argv[2] + "/_status_*.csv"):
    for r in csv.DictReader(open(f)):
        if r["uid"] not in st or r["ok"] == "1":
            st[r["uid"]] = r
c = collections.Counter(); hrs = collections.Counter(); err = collections.Counter()
for u, r in rows.items():
    k = (r["role"], r["lang"]); c[k, "listed"] += 1
    if u in st:
        c[k, "tried"] += 1
        if st[u]["ok"] == "1":
            c[k, "ok"] += 1; hrs[k] += float(r["dur"]) / 3600
        else:
            err[st[u]["error"][:60]] += 1
for k in sorted({k for k, _ in c}):
    print(k, {m: c[k, m] for m in ("listed", "tried", "ok")}, f"hours ok {hrs[k]:.2f}")
print("top errors:", err.most_common(6))
PY
cp "$LP"/raw/_status_*.csv "$OUT/" 2>/dev/null
exit $rc
