#!/bin/bash
# lipaudit: kind=rtx
# lipaudit: after=j004-talkvid-download-5,j005-talkvid-syncnet
#SBATCH --job-name=lipaudit-talkvid-all
#SBATCH --partition=@GPU_PARTITION@
#SBATCH --gres=@RTX_GRES@
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
# Phase A on every downloaded TalkVid clip (j005 covered only the first batch). Embeddings cached by j005 are reused.
set -euo pipefail
source @ENV@
OUT=@RUN@; mkdir -p "$OUT"
python scripts/embed_clips.py --manifest @WORK@/data/talkvid_yt.csv --out @WORK@/cache/talkvid_yt \
  --weights @WORK@/weights --det-scale 0.5
python scripts/analyze_offsets.py --manifest @WORK@/data/talkvid_yt.csv \
  --emb @WORK@/cache/talkvid_yt/emb/syncnet_v2 --out "$OUT" --ref English
python scripts/regress_syncc.py --run "$OUT" --manifest @WORK@/data/talkvid_yt.csv | tee "$OUT/regression.txt"
python scripts/plot_summary.py --run "$OUT" --title "Phase A: SyncNet on TalkVid, all downloaded clips"
