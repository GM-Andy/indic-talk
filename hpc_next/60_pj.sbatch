#!/bin/bash
# Predictive sync judge (research/judge/, prereg research/judge/PREREG_PJ.md).
# MODE=feat_design  SyncNet v2 window embeddings (+ MediaPipe aperture) and MMS features for design dev r100,swap
# MODE=feat_mt      same for MultiTalk train tracks ($WORK/mt_train/tracks, en+ja), SHARD i/k
# MODE=feat_tv      MMS features for TalkVid speed versions r076,r100,r132 (SyncNet embeddings exist in backlog_emb)
# MODE=train        train the preregistered arms (ARMS), writes $PJ/runs/<arm>
# MODE=score        score design dev and TalkVid speed versions with every run, then pj_analyse.py
# MODE=lsec         CPU: exact LSE-C and variants from cached TalkVid SyncNet embeddings, cohort null (pj_lsec.py)
# MODE=smooth       CPU: temporal-smoothing intervention on LSE-C vs distance at the correct lag (pj_smooth.py)
# MODE=smoke        tiny version of all of the above in a separate tree ($PJ/smoke)
# Features stay on scratch under $PJ; only CSV/JSON/MD go to RESULTS. ~6 GPU-h total on a 24 GB slice [estimate].
#SBATCH --job-name=pj
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=slurm-%x-%j.log
set -uo pipefail
CODE=${HPCQ_CODE:-$(cd "$(dirname "$0")/.." && pwd)}
export WORK=${WORK:-/scratch/$USER/indicsync_v2}
VENV=${VENV:-$WORK/envs/indicsync2}; SN=${SYNCNET_DIR:-$WORK/software/syncnet_python}
RESULTS=${RESULTS:-${HPCQ_OUT:-$CODE/research/judge/results}}
PJ=${PJ_ROOT:-$WORK/pj}; MODE=${MODE:?}
[ "$MODE" = smoke ] && PJ=$PJ/smoke
DV=${DESIGN_VERSIONS:-$WORK/design_versions}; DMAN=$CODE/hpc_next/results_hpc/design_manifest_dev.csv
TRACKS=${TRACKS:-$WORK/mt_train/tracks}; TVV=${TV_VERSIONS:-$WORK/versions}; TVEMB=${TV_EMB:-$WORK/backlog_emb/syncnet}
MP=${MP_TASK:-$WORK/software/face_landmarker.task}
export XDG_CACHE_HOME=$WORK/cache/xdg TORCH_HOME=$WORK/cache/torch MPLCONFIGDIR=$WORK/cache/mpl HF_HUB_OFFLINE=1 PATH=$WORK/bin:$PATH
mkdir -p "$RESULTS" "$PJ"/{emb_design,mms_design,emb_mt,mms_mt,mms_tv,runs} "$MPLCONFIGDIR"
source "$VENV/bin/activate"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1
SH=${SHARD:-0/1}; SI=${SH%%/*}; SK=${SH##*/}
J=$CODE/research/judge
lim() { [ "$MODE" = smoke ] && echo "--limit $1"; }
rc=0

feat_design() {
  python "$CODE/fix/extract.py" --versions_dir "$DV" --versions r100,swap --manifest "$DMAN" --out "$PJ/emb_design" \
    --syncnet_dir "$SN" --mp_model "$MP" --resume --shard "$SI" --nshards "$SK" $(lim 24) > "$RESULTS/extract_design_$SI.log" 2>&1
  local r1=$?; tail -n 2 "$RESULTS/extract_design_$SI.log"; cp "$PJ"/emb_design/extract_log_*.csv "$RESULTS/" 2>/dev/null
  python "$J/pj_mms.py" --versions_dir "$DV" --manifest "$DMAN" --versions r100,swap --out "$PJ/mms_design" \
    --shard "$SI" --nshards "$SK" $(lim 24); local r2=$?
  echo "feat_design: extract rc $r1, mms rc $r2; npz $(ls "$PJ"/emb_design/*.npz 2>/dev/null | wc -l) / $(ls "$PJ"/mms_design/*.npz 2>/dev/null | wc -l)"
  [ $r1 = 0 ] && [ $r2 = 0 ]
}
feat_mt() {
  echo "tracks on disk: $(ls "$TRACKS"/*.mp4 2>/dev/null | wc -l)"
  python "$CODE/fix/extract.py" --clips_dir "$TRACKS" --out "$PJ/emb_mt" --syncnet_dir "$SN" --mp_model /none --resume \
    --shard "$SI" --nshards "$SK" $(lim 80) > "$RESULTS/extract_mt_$SI.log" 2>&1
  local r1=$?; tail -n 2 "$RESULTS/extract_mt_$SI.log"
  python "$J/pj_mms.py" --clips_dir "$TRACKS" --prefix mt_en_,mt_ja_,mt_zh_,mt_hi_ --out "$PJ/mms_mt" \
    --shard "$SI" --nshards "$SK" $(lim 80); local r2=$?
  echo "feat_mt: extract rc $r1, mms rc $r2; npz $(ls "$PJ"/emb_mt/*.npz 2>/dev/null | wc -l) / $(ls "$PJ"/mms_mt/*.npz 2>/dev/null | wc -l)"
  [ $r1 = 0 ] && [ $r2 = 0 ]
}
feat_tv() {
  python "$J/pj_mms.py" --versions_dir "$TVV" --manifest "$CODE/hpc_next/results_hpc/judge_sample.csv" \
    --versions r076,r100,r132 --out "$PJ/mms_tv" $(lim 6)
}
# Arms: name:target:langs:lam_nce:clip_scale:seed. First three = primary (PREREG_PJ.md); rest = ablations.
ARMS=${ARMS:-"P_s0:mms:en:1:1:0 P_s1:mms:en:1:1:1 P_s2:mms:en:1:1:2 noNCE:mms:en:0:1:0 synA:syncnet_a:en:1:1:0 enja:mms:en,ja:1:1:0 noScale:mms:en:1:0:0"}
ARMS=${ARMS//[;@]/ }   # task env values cannot hold spaces or ";" (worker SAFE_RE): separate arms with "@"
train() {
  local steps=${STEPS:-6000}; [ "$MODE" = smoke ] && steps=200
  for arm in $ARMS; do
    IFS=: read -r name tgt langs lam cs seed mpl <<< "$arm"
    [ -s "$PJ/runs/$name/summary.json" ] && { echo "$name: done"; continue; }
    python "$J/pj_train.py" --syncnet_dir "$PJ/emb_mt" --mms_dir "$PJ/mms_mt" --meta "$CODE/hpc_next/results_hpc/multitalk_train.csv" \
      --langs "$langs" --max_per_lang "${mpl:-0}" --target "$tgt" --lam_nce "$lam" --clip_scale "$cs" --seed "$seed" --steps "$steps" \
      $( [ "$MODE" = smoke ] && echo "--min_clips 10" ) --out "$PJ/runs/$name" 2>&1 | grep -E "clips|PCA|step': (1000|3000|6000|200)\b|done|diverged|Error|error" | cut -c1-400
    cp "$PJ/runs/$name/train_log.csv" "$RESULTS/train_log_$name.csv" 2>/dev/null
    cp "$PJ/runs/$name/summary.json" "$RESULTS/summary_$name.json" 2>/dev/null || rc=1
  done
}
score() {
  # DESIGN_DATASETS: the first design build had language-dependent AV offsets in TalkVid and MultiTalk clips
  # (D2 thread, 28 Nov); score only VoxBlink2 design clips until the rebuild lands, then rerun with all three.
  local runs; runs=$(for arm in $ARMS; do d=$PJ/runs/${arm%%:*}; [ -s "$d/model.pt" ] && echo "$d"; done | paste -sd,)
  echo "runs: $runs"
  python "$J/pj_score.py" --syncnet_dir "$TVEMB" --mms_dir "$PJ/mms_tv" --manifest "$CODE/hpc_next/results_hpc/judge_sample.csv" \
    --versions "${TV_SCORE_VERSIONS:-r076,r100,r132}" --true_versions "${TV_SCORE_VERSIONS:-r076,r100,r132}" --shifts 0 \
    --runs "$runs" --K "${K:-300}" --fast "${FAST:-1}" --search_tol "${SEARCH_TOL:-1}" --out "$RESULTS/pj_scores_speed${OUT_TAG:-}.csv" $(lim 6) || rc=1
  [ "${SKIP_DESIGN:-0}" = 1 ] && return
  local ds=${DESIGN_DATASETS:-voxblink2}
  python "$J/pj_score.py" --syncnet_dir "$PJ/emb_design" --mms_dir "$PJ/mms_design" --manifest "$DMAN" --datasets "$ds" \
    --versions r100,swap --runs "$runs" --K "${K:-300}" --fast "${FAST:-1}" --search_tol "${SEARCH_TOL:-1}" --lipfeat "$PJ/emb_design/extract_log_*.csv" \
    --out "$RESULTS/pj_scores_design_${ds//,/_}${OUT_TAG:-}.csv" $(lim 12) || rc=1
  python "$J/pj_analyse.py" "$RESULTS/pj_scores_design_${ds//,/_}${OUT_TAG:-}.csv" "$RESULTS/analysis_design_${ds//,/_}${OUT_TAG:-}" "${BOOT:-1000}" \
    > "$RESULTS/analysis_design.log" 2>&1 || rc=1
  tail -n 3 "$RESULTS/analysis_design.log"
}
case "$MODE" in
  feat_design) feat_design || rc=1 ;;
  feat_mt) feat_mt || rc=1 ;;
  feat_tv) feat_tv || rc=1 ;;
  lsec) python "$J/pj_lsec.py" --emb_dir "$TVEMB" --manifest "$CODE/hpc_next/results_hpc/judge_sample.csv" --version r100 \
          --K "${K:-300}" --out "$RESULTS/lsec_scores_tv577.csv" || rc=1 ;;
  smooth) python "$J/pj_smooth.py" --emb_dir "$TVEMB" --manifest "$CODE/hpc_next/results_hpc/judge_sample.csv" --version r100 \
          --out "$RESULTS/smooth_tv577.csv" || rc=1 ;;
  train) train ;;
  score) score ;;
  smoke) feat_design || rc=1; feat_mt || rc=1; feat_tv || rc=1
         ARMS="P_s0:mms:en,ja:1:1:0 synA:syncnet_a:en,ja:1:1:0"; train; BOOT=20; K=40; score ;;
  *) echo "unknown MODE $MODE"; exit 2 ;;
esac
echo "exit $rc"; exit $rc
