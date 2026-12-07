#!/bin/bash
# Login node: head/objective/scoring ladder report from saved clip scores (scripts/analyze_ladder.py and
# scripts/plot_ladder.py). Env RES=<results_encdesign prefix> (default prof_prelim). Ships the leaderboards,
# ladder CSVs and figures (small text and PNG files only). SPECS=<RES suffix>:<dataset>,.. overrides the sets.
set -uo pipefail
W=/scratch/$USER/indicsync_v2; PY=$W/envs/indicsync2/bin/python
export MPLCONFIGDIR=$W/cache/mpl
R=$W/articsync_v3/results_encdesign/${RES:-prof_prelim}
SPECS=${SPECS:-dev:talkvid,dev:vb2_dev,vb2_b1:vb2_b1,zeroshot_6lang:zeroshot_6lang}
for spec in ${SPECS//,/ }; do
  d=${spec%%:*}; ds=${spec##*:}; dir=${R}_$d
  [ -d "$dir" ] || { echo "missing $dir"; continue; }
  if [ -n "${BASE:-}" ]; then  # arms not re-scored in this run: take their clip scores from the BASE run
    for b in ${BASE//,/ }; do  # comma-separated, first wins
      for f in "$W/articsync_v3/results_encdesign/${b}_$d"/clip_scores_*.csv; do
        [ -e "$f" ] && { [ -e "$dir/$(basename "$f")" ] || cp "$f" "$dir/"; }
      done
    done
  fi
  "$PY" -u "$HPCQ_CODE/scripts/analyze_ladder.py" --dir "$dir" --ds "$ds" --n_boot "${N_BOOT:-1000}" --out "$HPCQ_OUT" 2>&1 | grep -v -i warn
  [ -f "$HPCQ_OUT/ladder_${ds}_v_null.csv" ] && "$PY" "$HPCQ_CODE/scripts/plot_ladder.py" --csv "$HPCQ_OUT/ladder_${ds}_v_null.csv" \
    --title "$ds, clean video (preliminary)" --out "$HPCQ_OUT/ladder_${ds}.png"
  cp "$dir"/leaderboard*.csv "$dir"/per_seed*.csv "$HPCQ_OUT/" 2>/dev/null
  for f in "$dir"/leaderboard*.csv; do [ -f "$f" ] && cp "$f" "$HPCQ_OUT/${d}_$(basename "$f")"; done
done
ls -la "$HPCQ_OUT"
