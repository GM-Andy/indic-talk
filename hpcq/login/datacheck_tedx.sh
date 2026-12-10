#!/bin/bash
# Login node: TEDx stage talks as a second source type (research/datacheck/tedx.py).
# Env: MODE list|probe|caps, SHARD i/k, N (probe: videos per title script), caps uses research/datacheck/tedx_talks.csv, MAX_MIN.
# Output under $WORK/datacheck/tedx/, small CSVs copied to the job output.
set -uo pipefail
WORK=${WORK:-/scratch/tanmay.mohan.ug24/indicsync_v2}
CODE=${HPCQ_CODE:-$(cd "$(dirname "$0")/../.." && pwd)}
D=$WORK/datacheck/tedx; OUT=${HPCQ_OUT:-$D/out}; LP=$WORK/langpilot
mkdir -p "$OUT" "$D"
export PATH=$WORK/bin:$WORK/envs/indicsync2/bin:$PATH XDG_CACHE_HOME=$WORK/cache/xdg YTDLP=$LP/bin/yt-dlp
"$YTDLP" --version
S=${SHARD:-0/1}; T=${S/\//of}
case ${MODE:-list} in
  list)  python3 "$CODE/research/datacheck/tedx.py" list "$D/list.csv"; rc=$?
         cp "$D/list.csv" "$OUT/"
         python3 -c "import pandas as pd; d=pd.read_csv('$D/list.csv'); print(d.script.value_counts())" ;;
  probe) python3 "$CODE/research/datacheck/tedx.py" probe "$D/list.csv" "$D/probe_$T.csv" "$S" "${N:-600}"; rc=$?
         cp "$D/probe_$T.csv" "$OUT/"
         python3 -c "import pandas as pd; d=pd.read_csv('$D/probe_$T.csv'); print(len(d), d.error.notna().sum()); print(pd.crosstab(d.script, d.asr_lang.fillna('-').str.split(';').str[0]).T.sort_values('latin', ascending=False).head(30) if 'latin' in set(d.script) else d.asr_lang.value_counts().head(20))" ;;
  caps)  python3 "$CODE/research/datacheck/tedx.py" caps "$CODE/research/datacheck/tedx_talks.csv" "$D/caps" "$S"; rc=$?
         ls "$D/caps" | wc -l
         python3 "$CODE/research/datacheck/tedx_segments.py" "$CODE/research/datacheck/tedx_talks.csv" "$D/caps" "$D/utts.csv"
         mkdir -p "$LP/sel_tx" && cp "$D/utts.csv" "$LP/sel_tx/utts.csv"
         cp "$D/utts.csv" "$OUT/tedx_utts.csv" ;;
esac
exit ${rc:-0}
