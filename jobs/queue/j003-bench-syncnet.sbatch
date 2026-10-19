#!/bin/bash
# lipaudit: kind=rtx
# lipaudit: after=j002-gpu-smoke
#SBATCH --job-name=lipaudit-bench
#SBATCH --partition=@GPU_PARTITION@
#SBATCH --gres=@RTX_GRES@
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
# TalkVid-Bench (195 clips, 15 languages): SyncNet clip scores, offset recovery, discrimination.
# Same code as the cloud CPU pilot; re-running on GPU checks reproducibility.
set -euo pipefail
source @ENV@
OUT=@RUN@; mkdir -p "$OUT"
python scripts/embed_clips.py --manifest @WORK@/data/talkvid_bench.csv --out @WORK@/cache/talkvid_bench \
  --weights @WORK@/weights --det-scale 0.5
python scripts/analyze_offsets.py --manifest @WORK@/data/talkvid_bench.csv \
  --emb @WORK@/cache/talkvid_bench/emb/syncnet_v2 --out "$OUT" --ref English
cp @WORK@/cache/talkvid_bench/embed_log_0.jsonl "$OUT/"
python scripts/regress_syncc.py --run "$OUT" --manifest @WORK@/data/talkvid_bench.csv | tee "$OUT/regression.txt"
python scripts/plot_summary.py --run "$OUT" --title "j003-bench-syncnet"
