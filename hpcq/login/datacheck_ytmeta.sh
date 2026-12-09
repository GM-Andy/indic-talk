#!/bin/bash
# Login node: YouTube metadata (channel, category, upload date) for one video per speaker of the
# VoxBlink2 audit clips, the training-language arms and wave 2 (research/datacheck/yt_meta.py).
# Env: SHARD i/k (default 0/1), MAX_MIN (220). Output $WORK/datacheck/yt_meta_<i>of<k>.csv, copied to the job output.
set -uo pipefail
WORK=${WORK:-/scratch/tanmay.mohan.ug24/indicsync_v2}
CODE=${HPCQ_CODE:-$(cd "$(dirname "$0")/../.." && pwd)}
OUT=${HPCQ_OUT:-$WORK/datacheck/out}; D=$WORK/datacheck; LP=$WORK/langpilot
mkdir -p "$OUT" "$D"
export PATH=$WORK/bin:$WORK/envs/indicsync2/bin:$PATH XDG_CACHE_HOME=$WORK/cache/xdg YTDLP=$LP/bin/yt-dlp
"$YTDLP" --version
# VoxBlink2 Split A audit clips: metadata table with youtube_id (ArticSync data/audit/meta_voxblink2_a.csv)
META_A=$CODE/research/datacheck/meta_voxblink2_a.csv
S=${SHARD:-0/1}; O=$D/yt_meta_${S/\//of}.csv
python3 "$CODE/research/datacheck/yt_meta.py" "$O" "$S" \
  "vb2_a:$META_A" "lp_train:$LP/sel/utts.csv:train" "lp_train_zh:$LP/sel_c/utts.csv:train" \
  "lp_wave2:$LP/sel_c/utts.csv:eval" "lp_dev:$LP/sel/utts.csv:eval" \
  "multitalk:$CODE/research/audit/tables/audit_multitalk.csv"
rc=$?
cp "$O" "$OUT/"
python3 -c "import pandas as pd; d=pd.read_csv('$O'); print(len(d), 'rows, errors', d.error.notna().sum()); print(d[d.error.isna()].groupby(['set','lang']).category.value_counts(normalize=True).round(2).head(60))"
exit $rc
