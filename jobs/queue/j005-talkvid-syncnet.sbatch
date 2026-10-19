#!/bin/bash
# lipaudit: kind=rtx
# lipaudit: after=j004-talkvid-download-1,j003-bench-syncnet
#SBATCH --job-name=lipaudit-talkvid
#SBATCH --partition=@GPU_PARTITION@
#SBATCH --gres=@RTX_GRES@
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
# SyncNet on the downloaded TalkVid clips (Hindi, English, controls). Cached embeddings make it resumable.
set -euo pipefail
source @ENV@
OUT=@RUN@; mkdir -p "$OUT"
python scripts/embed_clips.py --manifest @WORK@/data/talkvid_yt.csv --out @WORK@/cache/talkvid_yt \
  --weights @WORK@/weights --det-scale 0.5
python scripts/analyze_offsets.py --manifest @WORK@/data/talkvid_yt.csv \
  --emb @WORK@/cache/talkvid_yt/emb/syncnet_v2 --out "$OUT" --ref English
python scripts/regress_syncc.py --run "$OUT" --manifest @WORK@/data/talkvid_yt.csv | tee "$OUT/regression.txt"
python scripts/plot_summary.py --run "$OUT" --title "j005-talkvid-syncnet"
