#!/bin/bash
# lipaudit: kind=rtx
# lipaudit: after=j008-setup-latentsync,j003-bench-syncnet
#SBATCH --job-name=lipaudit-stablesync
#SBATCH --partition=@GPU_PARTITION@
#SBATCH --gres=@RTX_GRES@
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=06:00:00
# Decisive check before scaling up: does LatentSync's StableSyncNet (multilingual training data) show
# the same English premium that SyncNet showed in the TalkVid-Bench pilot? Smoke test on 5 clips first.
set -euo pipefail
source @ENV@
OUT=@RUN@; mkdir -p "$OUT"
ARGS="--latentsync @WORK@/ext/LatentSync --ckpt @WORK@/weights/stable_syncnet.pt --insightface-root @WORK@/weights/insightface"
python scripts/embed_stablesync.py --manifest @WORK@/data/talkvid_bench.csv --out @WORK@/cache/talkvid_bench $ARGS --limit 5
python scripts/embed_stablesync.py --manifest @WORK@/data/talkvid_bench.csv --out @WORK@/cache/talkvid_bench $ARGS
cp @WORK@/cache/talkvid_bench/embed_stablesync_log.jsonl "$OUT/"
python scripts/analyze_offsets.py --manifest @WORK@/data/talkvid_bench.csv \
  --emb @WORK@/cache/talkvid_bench/emb/stable_syncnet --out "$OUT" --ref English
python scripts/regress_syncc.py --run "$OUT" --manifest @WORK@/data/talkvid_bench.csv | tee "$OUT/regression.txt"
python scripts/plot_summary.py --run "$OUT" --title "StableSyncNet on TalkVid-Bench (same clips as the SyncNet pilot)"
