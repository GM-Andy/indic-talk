#!/bin/bash
# Login node (has internet, CPU only): download the VoxBlink2 wave 2 confirmatory set
# (scrape/voxblink2/wave2/PREREG_WAVE2.md) with the VoxBlink2 face-box crop (512x512, 25 fps, 16 kHz mono),
# one language at a time, then run the faster-whisper language check on that language's clips.
# Polite by construction: N_PAR=2 workers, random 6 to 15 s sleep per request, stop after STOP_AFTER
# consecutive rate-limit errors (exit 3). Resumable: rerun the same job spec under a new id to continue.
# Cookies: only from the environment (YTDLP_COOKIES = path to a cookies file), never from the repo.
# Clips stay on scratch ($WORK/vb2w2_clips); only status, language-check and summary CSVs go to HPCQ_OUT.
# Env: WORK, LANGS (default ja,ko,hi,zh,en), N_PAR (2), YTDLP_SLEEP_MIN (6), YTDLP_SLEEP_MAX (15), STOP_AFTER (5), MAX_RANK (smoke: only the first N speakers per language).
set -uo pipefail
WORK=${WORK:-/scratch/tanmay.mohan.ug24/indicsync_v2}
CODE=${HPCQ_CODE:-$(cd "$(dirname "$0")/../.." && pwd)}
W2=$CODE/scrape/voxblink2/wave2
SAMPLE=$W2/vb2_wave2_sample.csv LANGS=${LANGS:-ja,ko,hi,zh,en} N_PAR=${N_PAR:-2}
OUT=${HPCQ_OUT:-$WORK/vb2w2_out}; CLIPS=$WORK/vb2w2_clips; mkdir -p "$OUT" "$WORK/bin" "$CLIPS"
export PATH=$WORK/bin:$WORK/envs/indicsync2/bin:$PATH XDG_CACHE_HOME=$WORK/cache/xdg HF_HOME=$WORK/cache/huggingface
export YT_ANDROID=1 YTDLP_SLEEP_MIN=${YTDLP_SLEEP_MIN:-6} YTDLP_SLEEP_MAX=${YTDLP_SLEEP_MAX:-15} STOP_AFTER=${STOP_AFTER:-5}
command -v ffmpeg >/dev/null || { echo "no ffmpeg on PATH" >&2; exit 4; }
command -v yt-dlp >/dev/null || { curl -sSL -o "$WORK/bin/yt-dlp" https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp_linux && chmod +x "$WORK/bin/yt-dlp"; }
yt-dlp --version; [ -n "${YTDLP_COOKIES:-}" ] && echo "cookies: set in env (not used by the android client)" || echo "cookies: none"
[ -s "$SAMPLE" ] || { echo "missing $SAMPLE" >&2; exit 4; }
rc=0
for L in ${LANGS//,/ }; do
  echo "== $L $(date -u +%FT%TZ)"
  python3 "$W2/vb2_download.py" "$SAMPLE" "$CLIPS" "$N_PAR" "$L" "${MAX_RANK:-1000000000}"; rc=$?
  cp "$CLIPS/_status.csv" "$OUT/download_status.csv"
  python3 "$W2/vb2_lid.py" "$SAMPLE" "$CLIPS" "$WORK/vb2w2_lid.csv" || echo "lid failed for $L"
  cp "$WORK/vb2w2_lid.csv" "$OUT/lid.csv"
  [ $rc -eq 3 ] && { echo "rate limited during $L: stopping; rerun to resume"; break; }
done
python3 - "$SAMPLE" "$OUT" <<'PY' | tee "$OUT/wave2_summary.txt"
import csv, collections, sys
s = {r["uid"]: r for r in csv.DictReader(open(sys.argv[1]))}
st = {r["uid"]: r for r in csv.DictReader(open(sys.argv[2] + "/download_status.csv"))}
lid = {r["uid"]: r for r in csv.DictReader(open(sys.argv[2] + "/lid.csv"))}
c, ok_spk = collections.Counter(), collections.defaultdict(set)
for u, r in s.items():
    L = r["lang"]; c[L, "listed"] += 1
    if u in st: c[L, "tried"] += 1
    if st.get(u, {}).get("ok") == "1": c[L, "downloaded"] += 1
    p = float(lid[u]["p_hiur"] if L == "hi" else lid[u]["p_target"]) if u in lid else 0
    if u in lid and p >= 0.8 and st[u]["oob"] != "1":
        c[L, "lid_ok"] += 1; ok_spk[L].add(r["spk"])
for L in sorted({k for k, _ in c}):
    print(L, {m: c[L, m] for m in ("listed", "tried", "downloaded", "lid_ok")}, "speakers with >= 1 clip ok:", len(ok_spk[L]))
PY
exit $rc
