#!/bin/bash
# lipaudit: kind=rtx
# lipaudit: after=j005-talkvid-syncnet
#SBATCH --job-name=lipaudit-codeswitch
#SBATCH --partition=@GPU_PARTITION@
#SBATCH --gres=@RTX_GRES@
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
# Phase B1: Whisper large-v3 word timestamps on the Hindi TalkVid clips, then the within-clip
# Hindi-word vs English-word SyncNet comparison (the Hinglish natural experiment).
set -euo pipefail
source @ENV@
OUT=@RUN@; mkdir -p "$OUT"
export XDG_CACHE_HOME=@WORK@/cache/xdg   # whisper weights
python scripts/transcribe_words.py --manifest @WORK@/data/talkvid_yt.csv \
  --out @WORK@/cache/talkvid_yt/words_large-v3.jsonl --model large-v3 --languages Hindi
python scripts/analyze_codeswitch.py --words @WORK@/cache/talkvid_yt/words_large-v3.jsonl \
  --emb @WORK@/cache/talkvid_yt/emb/syncnet_v2 --out "$OUT"
python - <<'PY' > "$OUT/cmi_distribution.txt"
import json, collections
rows = [json.loads(l) for l in open("@WORK@/cache/talkvid_yt/words_large-v3.jsonl")]
bins = collections.Counter(min(int(r["cmi"] // 10) * 10, 50) for r in rows)
print("clips:", len(rows)); print("CMI bins:", dict(sorted(bins.items())))
print("Hinglish (CMI >= 15):", sum(r["cmi"] >= 15 for r in rows))
PY
# 30 random transcripts for the owner's by-ear spot check of the script labels. Kept on the HPC only:
# transcripts are more than derived statistics, so they never go to GitHub (CLAUDE.md).
mkdir -p @WORK@/review
shuf -n 30 --random-source=<(yes) @WORK@/cache/talkvid_yt/words_large-v3.jsonl \
  | python -c "import sys,json; [print(json.loads(l)['clip_id'], json.loads(l)['cmi'], json.loads(l)['text']) for l in sys.stdin]" \
  > @WORK@/review/spot_check_transcripts.txt
echo "spot-check file: @WORK@/review/spot_check_transcripts.txt" > "$OUT/spot_check_location.txt"
