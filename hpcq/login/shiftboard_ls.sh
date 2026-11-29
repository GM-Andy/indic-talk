#!/bin/bash
# Read-only: list judge score CSV names (deduped), artic* files, and a header for the shift-aware leaderboard.
W=/scratch/tanmay.mohan.ug24/indicsync_v2
echo "== factorsync/eval_csvs judges"; ls $W/factorsync/eval_csvs 2>&1 | sed -E 's/_(talkvid|vb2_dev|vb2)\.csv$//' | sort -u | tr '\n' ' '; echo
echo "== syncjudge/csv judges"; ls $W/syncjudge/csv 2>&1 | sed -E 's/_(talkvid|vb2_dev|vb2)\.csv$//;s/_s[0-9]+$//' | sort -u | tr '\n' ' '; echo
echo "== artic* (names only)"; find $W /scratch/tanmay.mohan.ug24 -maxdepth 4 \( -iname '*artic*' \) -not -path '*/clips/*' -not -path '*/envs/*' -not -path '*/hpcq/*' 2>/dev/null | head -30
echo "== sizes"; du -sh $W/factorsync/eval_csvs $W/syncjudge/csv 2>&1
echo "== header"; f=$(ls $W/factorsync/eval_csvs/synchformer*_vb2*.csv 2>/dev/null | head -1); echo $f; head -2 "$f"
