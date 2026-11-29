#!/bin/bash
# Login node, CPU only: shift-aware leaderboard from existing score CSVs (syncjudge/csv has every judge's harness CSV).
# Writes shiftboard_full.csv and shiftboard_clean.csv to HPCQ_OUT, plus a listing of ArticSync score-file candidates.
set -uo pipefail
W=/scratch/tanmay.mohan.ug24/indicsync_v2
PY=$W/envs/indicsync2/bin/python; [ -x "$PY" ] || PY=python3
export PYTHONPATH=$HPCQ_CODE
mkdir -p "$HPCQ_OUT"
JUD='^(?!lagj_(last_layer|no_aug|no_evnorm|data_|enc_en)|avhz_ja|avhz_en_(L0|L1|dcos)|clipmeta)'
cd "$HPCQ_CODE" && nice -n 10 "$PY" -m syncjudge.shiftboard --csv_dirs "$W/syncjudge/csv,$W/factorsync/eval_csvs" --out "$HPCQ_OUT" --judges "$JUD" --n_boot "${N_BOOT:-1000}" 2>&1 | tail -60
echo "== articsync candidates"
find "$W/articsync_v3" "$W/factorsync/articsync_p1" "$W/factorsync/articsync_feats" -maxdepth 3 \( -name '*.csv' -o -name '*.json' -o -name '*.md' \) -size +1k 2>/dev/null | grep -v "/code/" | head -40 | tee "$HPCQ_OUT/articsync_files.txt"
for f in $(grep -E "score|eval|results" "$HPCQ_OUT/articsync_files.txt" | grep csv | head -2); do echo "-- $f"; head -2 "$f"; done
