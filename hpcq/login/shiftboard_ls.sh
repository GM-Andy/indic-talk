#!/bin/bash
# Read-only: list judge score CSVs (sizes, header, judge column values, v_null row counts) for the shift-aware leaderboard.
W=/scratch/tanmay.mohan.ug24/indicsync_v2
mkdir -p out
{
echo "== factorsync/eval_csvs"; ls -l $W/factorsync/eval_csvs 2>&1 | head -80
echo "== syncjudge/csv"; ls $W/syncjudge/csv 2>&1 | head -120
echo "== artic* files (names only)"; find $W -maxdepth 4 \( -iname '*artic*' -o -iname '*articsync*' \) -not -path '*/clips/*' -not -path '*/envs/*' 2>/dev/null | head -40
echo "== headers"
f=$(ls $W/factorsync/eval_csvs/*_vb2.csv 2>/dev/null | head -1); [ -n "$f" ] && head -3 "$f"
echo "== synchformer coherence sample"; f=$W/factorsync/eval_csvs/synchformer_as_vb2.csv; [ -f "$f" ] && head -2 "$f"
} > out/shiftboard_ls.txt 2>&1
cat out/shiftboard_ls.txt | head -150
