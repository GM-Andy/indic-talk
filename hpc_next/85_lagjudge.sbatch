#!/bin/bash
# LagJudge (research/syncjudge/PREREG_LAGJUDGE.md): feature cache, training, scoring, analysis.
# STAGE=feats_eval  DATASET=talkvid|vb2_dev SHARD=i/n [LIMIT]
# STAGE=feats_train SHARD=i/n [LIMIT]
# STAGE=train       ARMS=a,b SEEDS=0,1,2 [STEPS]
# STAGE=score       DATASET ZEROSHOT=0|1 [RUNS_GLOB]   (writes CSVs to WORK/syncjudge/csv)
# STAGE=analyse     [N_BOOT] (summaries to RESULTS)
#SBATCH --job-name=lagj
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
set -euo pipefail
export WORK="${WORK:-/scratch/$USER/indicsync_v2}"
export PATH="$WORK/bin:$PATH"
VENV="${VENV:-$WORK/envs/indicsync2}"
source "$VENV/bin/activate"
CODE="${HPCQ_CODE:-$(cd "$(dirname "$0")/.." && pwd)}"
RESULTS="${RESULTS:-$WORK/syncjudge/out}"
JW=${JW:-$WORK/software/judges}
export JW PYTHONPATH=$JW/pylib${PYTHONPATH:+:$PYTHONPATH}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MPLCONFIGDIR=$WORK/cache/mpl XDG_CACHE_HOME=$WORK/cache
export MP_TASK=${MP_TASK:-$WORK/software/face_landmarker.task}
SJ=$WORK/syncjudge
export TMPDIR="$SJ/tmp" OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
mkdir -p "$RESULTS" "$TMPDIR" "$SJ/feats" "$SJ/runs" "$SJ/csv" "$MPLCONFIGDIR"
cd "$CODE"
MAN_TV=$WORK/factorsync/manifests/eval_talkvid.csv
MAN_VB=$WORK/factorsync/manifests/eval_vb2_dev.csv
MAN_MT=$CODE/research/factorsync/manifests/train_mt.csv
man_of() { [ "$1" = talkvid ] && echo "$MAN_TV" || echo "$MAN_VB"; }
conds_of() { [ "$1" = talkvid ] && echo v_null,v_fps8,v_crf34,v_crf40,v_occ75,v_occfh50 || echo v_null,v_fps8,v_crf34,v_occ75,v_occfh50; }
nvidia-smi -L || true
df -h "$WORK" 2>&1 | tail -n 2 || true
du -sh "$SJ"/feats/* "$SJ"/runs "$SJ"/csv 2>&1 | tail -n 8 || true
quota -s 2>&1 | tail -n 4 || true
case "${STAGE:?}" in
  feats_eval)
    python -m syncjudge.feats --mode eval --dataset "$DATASET" --manifest "$(man_of "$DATASET")" --conds "${CONDS:-$(conds_of "$DATASET")}" \
      --out_dir "$SJ/feats/$DATASET" --shard "${SHARD:-0/1}" --limit "${LIMIT:-0}"
    ls "$SJ/feats/$DATASET" | wc -l > "$RESULTS/n_clips_$DATASET.txt" ;;
  feats_train)
    python -m syncjudge.feats --mode train --manifest "$MAN_MT" --out_dir "$SJ/feats/mt" --shard "${SHARD:-0/1}" --limit "${LIMIT:-0}"
    ls "$SJ/feats/mt" | wc -l > "$RESULTS/n_clips_mt.txt" ;;
  train)
    RD=$SJ/runs${RUNS_TAG:-}
    python -m syncjudge.train --feat_dir "$SJ/feats/mt" --manifest "$MAN_MT" --arms "$ARMS" --seeds "${SEEDS:-0,1,2}" \
      --steps "${STEPS:-4000}" --out "$RD"
    for d in "$RD"/*/; do n=$(basename "$d"); [ -f "$d/summary.json" ] && cp "$d/summary.json" "$RESULTS/summary_$n.json"; \
      [ -f "$d/train_log.csv" ] && cp "$d/train_log.csv" "$RESULTS/trainlog_$n.csv"; done ;;
  score)
    RUNS=$( (ls -d $SJ/runs${RUNS_TAG:-}/${RUNS_GLOB:-*}/ 2>/dev/null || true) | while read d; do [ -f "$d/model.pt" ] && printf '%s,' "${d%/}"; done || true)
    [ "${ZEROSHOT:-0}" = 0 ] && [ -z "$RUNS" ] && { echo "no runs"; exit 1; }
    python -m syncjudge.score --dataset "$DATASET" --manifest "$(man_of "$DATASET")" --feat_dir "$SJ/feats/$DATASET" \
      --runs "${RUNS%,}" --zeroshot "${ZEROSHOT:-0}" --out_dir "$SJ/csv${RUNS_TAG:-}" --conds "$(conds_of "$DATASET")"
    ls -la "$SJ/csv${RUNS_TAG:-}" | tail -n 40 ;;
  analyse)
    C=$SJ/csv${RUNS_TAG:-}
    # Import every baseline CSV the FactorSync harness wrote (SyncNet family, Synchformer, AV-HuBERT, fine-tunes),
    # split by judge so analyse sees <judge>_<dataset>.csv. Names: <kind>_talkvid.csv, <kind>_vb2.csv (-> vb2_dev).
    python - "$WORK/factorsync/eval_csvs" "$C" <<'PY'
import glob, os, re, sys
import pandas as pd
src, dst = sys.argv[1], sys.argv[2]
for f in sorted(glob.glob(src + "/*.csv")):
    b = os.path.basename(f)[:-4]
    m = re.match(r"(.+)_(talkvid|vb2_dev|vb2)$", b)
    if not m or b.startswith(("lagj", "avhz")):
        continue
    ds = "vb2_dev" if m.group(2).startswith("vb2") else "talkvid"
    try:
        d = pd.read_csv(f, dtype=str)
    except Exception as e:
        print("skip", f, e); continue
    if "judge" not in d:
        continue
    for j, g in d.groupby("judge"):
        g.to_csv(f"{dst}/{j}_{ds}.csv", index=False)
    print("imported", b, sorted(d.judge.unique()), len(d))
PY
    ls "$WORK"/factorsync/eval_csvs/ > "$RESULTS/harness_csvs.txt" || true
    ls "$C" > "$RESULTS/analyse_inputs.txt"
    python -m syncjudge.analyse --csv_dir "$C" --out "$RESULTS" --n_boot "${N_BOOT:-1000}" --judges "$(if [ -n "${JUDGES:-}" ]; then echo "^($(echo "$JUDGES" | tr , "|"))"; else echo .; fi)" --ref "${REF:-avhz_en_L3}" ;;
esac
echo DONE_LAGJ
