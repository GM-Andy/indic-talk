#!/bin/bash
# CPU (backlog task, gpu "none"): convert downloaded yield-audit clips to 25 fps H.264 + 16 kHz
# mono, as replication/rep_judges.py expects, while the login-node download is still running.
# Loops until DL_DONE exists and every raw clip is converted. Env: NPROC (parallel ffmpeg, 12).
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=12
#SBATCH --mem=16G
#SBATCH --time=08:00:00
set -uo pipefail
WORK=${WORK:-/scratch/tanmay.mohan.ug24/indicsync_v2}
RAW=$WORK/yield_raw OUTD=$WORK/yield_clips; mkdir -p "$OUTD"
DL_DONE=${DL_DONE:?path that appears when the download finishes}
NPROC=${NPROC:-12}; export PATH=$WORK/bin:$PATH OUTD
command -v ffmpeg >/dev/null || { echo "no ffmpeg in $WORK/bin" >&2; exit 2; }
conv() { u=$(basename "$1" .mp4); o=$OUTD/$u.mp4; [ -s "$o" ] && return 0
  ffmpeg -nostdin -v error -y -i "$1" -r 25 -c:v libx264 -crf 18 -preset veryfast -threads 1 -ac 1 -ar 16000 -c:a aac "$o.tmp.mp4" \
    && mv "$o.tmp.mp4" "$o" || { rm -f "$o.tmp.mp4"; echo "convert failed: $u"; }; }
export -f conv
while :; do
  final=0; [ -e "$DL_DONE" ] && final=1
  # files untouched for 2+ minutes only, so a clip yt-dlp is still writing is left for the next pass
  todo=$(find "$RAW" -maxdepth 1 -name '*.mp4' -mmin +2 | while read -r f; do [ -s "$OUTD/$(basename "$f")" ] || echo "$f"; done)
  n=$(printf '%s' "$todo" | grep -c . || true)
  [ "$n" -gt 0 ] && { echo "$(date +%T) converting $n"; printf '%s\n' "$todo" | xargs -r -P "$NPROC" -I{} bash -c 'conv "$@"' _ {}; }
  if [ "$final" = 1 ]; then sleep 150; [ -n "${again:-}" ] && break; again=1; continue; fi
  sleep 120
done
echo "converted clips: $(ls "$OUTD"/*.mp4 | wc -l)" | tee "$HPCQ_OUT/yield_convert_summary.txt"
