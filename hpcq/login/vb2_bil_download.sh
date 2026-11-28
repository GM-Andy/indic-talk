#!/bin/bash
# Login node (has internet): download the bilingual VoxBlink2 clips (same speakers in two languages, 2 clips per
# language per speaker; research/backlog/bilingual/vb2_bilingual_sample.py) with the VoxBlink2 face box crop
# (512x512, 25 fps, 16 kHz mono), then run the faster-whisper language check on each clip.
# Clips stay on scratch ($WORK/${TAG}_clips); only the status and language-check CSVs go to HPCQ_OUT.
# Env: WORK, SAMPLE (default research/backlog/bilingual/vb2_bil_enja_enzh.csv), TAG (bil1), N_PAR (6).
set -uo pipefail
WORK=${WORK:-/scratch/tanmay.mohan.ug24/indicsync_v2}
CODE=${HPCQ_CODE:-$(cd "$(dirname "$0")/../.." && pwd)}
SAMPLE=${SAMPLE:-$CODE/research/backlog/bilingual/vb2_bil_enja_enzh.csv} TAG=${TAG:-bil1} N_PAR=${N_PAR:-6}
OUT=${HPCQ_OUT:-$WORK/${TAG}_out}; mkdir -p "$OUT" "$WORK/bin" "$WORK/${TAG}_clips"
export PATH=$WORK/bin:$WORK/envs/indicsync2/bin:$PATH XDG_CACHE_HOME=$WORK/cache/xdg HF_HOME=$WORK/cache/huggingface
if ! command -v ffmpeg >/dev/null; then
  curl -sSL -o "$WORK/ffmpeg.tar.xz" https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz \
    && tar -xJf "$WORK/ffmpeg.tar.xz" -C "$WORK" && cp "$WORK"/ffmpeg-*-amd64-static/ffmpeg "$WORK"/ffmpeg-*-amd64-static/ffprobe "$WORK/bin/"
fi
command -v yt-dlp >/dev/null || { curl -sSL -o "$WORK/bin/yt-dlp" https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp_linux && chmod +x "$WORK/bin/yt-dlp"; }
ffmpeg -version | head -1; yt-dlp --version
CLIPS=$WORK/${TAG}_clips
YT_ANDROID=1 YTDLP_SLEEP=${YTDLP_SLEEP:-1} python3 "$CODE/research/backlog/bilingual/vb2_download.py" "$SAMPLE" "$CLIPS" "$N_PAR"
cp "$CLIPS/_status.csv" "$OUT/download_status.csv"
python3 "$CODE/research/backlog/bilingual/vb2_lid.py" "$SAMPLE" "$CLIPS" "$OUT/lid.csv"
python3 - "$SAMPLE" "$OUT" <<'PY'
import csv, collections, sys
s = {r["uid"]: r for r in csv.DictReader(open(sys.argv[1]))}
st = {r["uid"]: r for r in csv.DictReader(open(sys.argv[2] + "/download_status.csv"))}
lid = {r["uid"]: r for r in csv.DictReader(open(sys.argv[2] + "/lid.csv"))}
c = collections.Counter()
for u, r in s.items():
    k = (r["pair"], r["lang"])
    c[k, "listed"] += 1
    if st.get(u, {}).get("ok") == "1": c[k, "downloaded"] += 1
    if u in lid and float(lid[u]["p_target"]) >= 0.5 and st[u]["oob"] != "1": c[k, "lid_ok"] += 1
for k in sorted({k for k, _ in c}):
    print(k, {m: c[k, m] for m in ("listed", "downloaded", "lid_ok")})
# speakers with both languages' 2 clips passing
good = collections.defaultdict(lambda: collections.defaultdict(int))
for u, r in s.items():
    if u in lid and float(lid[u]["p_target"]) >= 0.5 and st[u]["oob"] != "1": good[(r["pair"], r["spk"])][r["lang"]] += 1
print("speakers with 2 clips ok in both languages:",
      dict(collections.Counter(p for (p, spk), d in good.items() if len(d) == 2 and all(v >= 2 for v in d.values()))))
PY
