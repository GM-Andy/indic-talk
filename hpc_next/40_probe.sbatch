#!/bin/bash
# Swarm internals sweep (research/swarm/internals/PREREG_SWEEP.md). One task per judge, MODE:
#   conv       JUDGE in syncnet_v2 | stable_syncnet | wav2lip_expert: dump layer taps (r076/r100/r132,
#              mouth gain 0.5/1.5), fit directions and probes on half A (40b dirs), erase/steer
#              interventions (40_probe_conv intervene), paired-bootstrap summary (40b summary).
#              syncnet_v2 also dumps the random-init SyncNet as the probe control.
#   synch      Synchformer global transformer on the tokens bk-int-synch saved (SY_EXPS).
#   avh_graft  weight grafting between AV-HuBERT base English and base Japanese (41).
#   avh_probe  CPU: layer probes and CKA on the hidden states bk-int-avh saved (42).
# Layer activations stay on scratch (DUMP); only CSV/npz summaries go to RESULTS.
# Smoke: LIMIT=3 BOOT=50. Resumable (dump skips existing files).
#SBATCH --job-name=probe_sweep
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%j.log
set -uo pipefail
REPO_DIR=${REPO_DIR:-${HPCQ_SCRIPT_DIR:-$(cd "$(dirname "$0")" && pwd)}}; export REPO_DIR
CODE=${HPCQ_CODE:-$REPO_DIR/..}
export WORK=${WORK:-/scratch/$USER/indicsync_v2}
export VERSIONS_DIR=${VERSIONS_DIR:-$WORK/versions}
export RESULTS=${RESULTS:-${HPCQ_OUT:-$REPO_DIR/results}}
export SAMPLE=${SAMPLE:-$REPO_DIR/results_hpc/judge_sample.csv}
export JUDGES_CSV=${JUDGES_CSV:-$REPO_DIR/results_hpc/judges.csv}
export INT_ROOT=${INT_ROOT:-$WORK/internals}
export DUMP=${DUMP:-$INT_ROOT/probe} DIRS_OUT=${DIRS_OUT:-$RESULTS}
export JW=${JW:-$WORK/software/judges} SY_DIR=${SY_DIR:-$WORK/software/Synchformer} LS_DIR=${LS_DIR:-$WORK/software/LatentSync}
export SYNCNET_DIR=${SYNCNET_DIR:-$WORK/software/syncnet_python} SYNCNET_PY_DIR=${SYNCNET_PY_DIR:-$WORK/software/syncnet_python}
export SYNCNET_PY=${SYNCNET_PY:-$REPO_DIR/syncnet_kaggle_bridge.py} SY_CKPT=${SY_CKPT:-23-12-23T18-33-57}
export MPLCONFIGDIR=$WORK/cache/mpl HF_HOME=$WORK/cache/huggingface XDG_CACHE_HOME=$WORK/cache TORCH_HOME=$WORK/cache/torch
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$JW/pylib${PYTHONPATH:+:$PYTHONPATH}
export PATH=$WORK/bin:$PATH LIMIT=${LIMIT:-0} BOOT=${BOOT:-1000}
mkdir -p "$RESULTS" "$DUMP" "$MPLCONFIGDIR"
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n1); echo "GPU: $GPU_NAME"
if [ -n "${VENV:-}" ]; then source "$VENV/bin/activate"; else source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"; conda activate "${ENV_NAME:-indicsync2}"; fi
(while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader; sleep 60; done) > "$RESULTS/gpumem_${SLURM_JOB_ID:-local}.log" 2>&1 &
MODE=${MODE:-conv}; NSH=${NSHARDS:-3}; rc=0

par() {  # run "$@" in NSH shards, logs RESULTS/<tag>_<i>.log
  local tag=$1; shift; local pids=()
  for i in $(seq 0 $((NSH - 1))); do SHARD=$i/$NSH OMP_NUM_THREADS=2 "$@" > "$RESULTS/${tag}_$i.log" 2>&1 & pids+=($!); done
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  for i in $(seq 0 $((NSH - 1))); do tail -n 2 "$RESULTS/${tag}_$i.log"; done
}

case "$MODE" in
conv)
  if [ "$JUDGE" = stable_syncnet ]; then
    export JUDGE_LIB=${HPCQ_RUN:-$RESULTS}/judge_lib.py
    sed -n "/^python - <<'PY'$/,/^syncnet_score = hook()$/p" "$REPO_DIR/08_judges.sbatch" | sed 1d > "$JUDGE_LIB"
    tail -n1 "$JUDGE_LIB" | grep -q '^syncnet_score = hook()$' || { echo "could not extract judge lib" >&2; exit 2; }
  fi
  echo "== dump $JUDGE"; STEP=dump par "dump_$JUDGE" python "$REPO_DIR/40_probe_conv.py"
  J2=$JUDGE
  if [ "$JUDGE" = syncnet_v2 ]; then JUDGE=syncnet_v2_rand STEP=dump par dump_rand python "$REPO_DIR/40_probe_conv.py"; J2=$JUDGE,syncnet_v2_rand; fi
  echo "== dirs and probes"; STEP=dirs JUDGES=$J2 python "$REPO_DIR/40b_probe_analyse.py" > "$RESULTS/dirs_$JUDGE.log" 2>&1 || rc=1
  tail -n 3 "$RESULTS/dirs_$JUDGE.log"
  echo "== intervene"; STEP=intervene DIRS=$DIRS_OUT/${JUDGE}_dirs.npz par "int_$JUDGE" python "$REPO_DIR/40_probe_conv.py"
  echo "== summary"; STEP=summary JUDGES=$JUDGE python "$REPO_DIR/40b_probe_analyse.py" > "$RESULTS/summary_$JUDGE.log" 2>&1 || rc=1
  tail -n 5 "$RESULTS/summary_$JUDGE.log" ;;
synch)
  export SYNCH_EMB=${SYNCH_EMB:-$INT_ROOT/synch}
  echo "== dump"; STEP=dump par dump_synch python "$REPO_DIR/40_probe_synch.py"
  TAGS=synch; [ "${SCORE:-mzp}" != mzp ] && TAGS=synch$SCORE
  JS=$(echo "${SY_EXPS:-23-12-23T18-33-57}" | sed "s/[^,]*/${TAGS}_&/g")
  STEP=dirs JUDGES=$JS python "$REPO_DIR/40b_probe_analyse.py" > "$RESULTS/dirs_synch.log" 2>&1 || rc=1; tail -n 3 "$RESULTS/dirs_synch.log"
  STEP=intervene DIRS="$DIRS_OUT/${TAGS}_{exp}_dirs.npz" par int_synch python "$REPO_DIR/40_probe_synch.py"
  STEP=summary JUDGES=$JS python "$REPO_DIR/40b_probe_analyse.py" > "$RESULTS/summary_synch.log" 2>&1 || rc=1; tail -n 5 "$RESULTS/summary_synch.log" ;;
avh_graft)
  export ROI_CACHE=${ROI_CACHE:-$INT_ROOT/roi_cache}
  NSH=1 par graft python "$REPO_DIR/41_avh_graft.py"
  STEP=summary JUDGES=avh_graft_en,avh_graft_ja python "$REPO_DIR/40b_probe_analyse.py" > "$RESULTS/summary_graft.log" 2>&1 || rc=1
  tail -n 40 "$RESULTS/summary_graft.log" ;;
avh_stitch)
  export ROI_CACHE=${ROI_CACHE:-$INT_ROOT/roi_cache}
  python "$REPO_DIR/43_avh_stitch.py" > "$RESULTS/stitch.log" 2>&1 || rc=1; tail -n 30 "$RESULTS/stitch.log"
  STEP=summary JUDGES=avh_stitch_en,avh_stitch_ja python "$REPO_DIR/40b_probe_analyse.py" > "$RESULTS/summary_stitch.log" 2>&1 || rc=1
  tail -n 30 "$RESULTS/summary_stitch.log" ;;
stable_graft)
  export JUDGE_LIB=${HPCQ_RUN:-$RESULTS}/judge_lib.py
  sed -n "/^python - <<'PY'$/,/^syncnet_score = hook()$/p" "$REPO_DIR/08_judges.sbatch" | sed 1d > "$JUDGE_LIB"
  tail -n1 "$JUDGE_LIB" | grep -q '^syncnet_score = hook()$' || { echo "could not extract judge lib" >&2; exit 2; }
  python "$REPO_DIR/44_stable_graft.py" > "$RESULTS/stable_graft.log" 2>&1 || rc=1; tail -n 40 "$RESULTS/stable_graft.log"
  STEP=summary JUDGES=stable_graft_en,stable_graft_ja python "$REPO_DIR/40b_probe_analyse.py" > "$RESULTS/summary_stable_graft.log" 2>&1 || rc=1
  tail -n 60 "$RESULTS/summary_stable_graft.log" ;;
dose_synch)  # S8: erase on degraded video (DOSE_SPECS="dir=ver1,ver2+dir2=ver3"), language-selective false rejects
  [ "${COND_SET:-}" = synch ] && export COND_RX='^erase[a-z]*\|.*\|(lang|rate|rand1s[0-9]|pc1)$'
  export SYNCH_EMB=${SYNCH_EMB:-$INT_ROOT/synch}; TAGS=synch${SCORE:-pmax}
  JS=$(echo "${SY_EXPS:-23-12-23T18-33-57}" | sed "s/[^,]*/${TAGS}_&/g")
  for spec in ${DOSE_SPECS//+/ }; do
    echo "== tokens ${spec#*=} from ${spec%%=*}"
    EMB_OUT=$SYNCH_EMB VERSIONS_DIR=${spec%%=*} VERSIONS=${spec#*=} PASS1_ONLY=1 python "$REPO_DIR/31_synch_internals.py" > "$RESULTS/tokens_$(echo ${spec#*=} | tr , _).log" 2>&1 || rc=1
    tail -n 2 "$RESULTS/tokens_$(echo ${spec#*=} | tr , _).log"
  done
  STEP=dirs JUDGES=$JS python "$REPO_DIR/40b_probe_analyse.py" > "$RESULTS/dirs_synch.log" 2>&1 || rc=1; tail -n 3 "$RESULTS/dirs_synch.log"
  for v in r100 $(for spec in ${DOSE_SPECS//+/ }; do echo ${spec#*=} | tr , ' '; done); do
    echo "== intervene $v"; INT_VER=$v STEP=intervene DIRS="$DIRS_OUT/${TAGS}_{exp}_dirs.npz" par "int_synch_$v" python "$REPO_DIR/40_probe_synch.py"
  done
  JUDGES=$JS OUT_TAG=synch python "$REPO_DIR/40c_dose_summary.py" > "$RESULTS/dose_summary_synch.log" 2>&1 || rc=1
  tail -n 60 "$RESULTS/dose_summary_synch.log" ;;
dose_conv)  # S8 for a conv judge whose dump exists (JUDGE); visual-tower edits on degraded video
  [ "${COND_SET:-}" = conv ] && export COND_RX='^erase\|.*\|(lang|rate|amp|artic|rand1s[0-9]|pc1)$'
  if [ "$JUDGE" = stable_syncnet ]; then
    export JUDGE_LIB=${HPCQ_RUN:-$RESULTS}/judge_lib.py
    sed -n "/^python - <<'PY'$/,/^syncnet_score = hook()$/p" "$REPO_DIR/08_judges.sbatch" | sed 1d > "$JUDGE_LIB"
  fi
  STEP=dirs JUDGES=$JUDGE python "$REPO_DIR/40b_probe_analyse.py" > "$RESULTS/dirs_$JUDGE.log" 2>&1 || rc=1; tail -n 3 "$RESULTS/dirs_$JUDGE.log"
  export COND_TOWERS=v
  echo "== intervene r100"; INT_VER=r100 STEP=intervene DIRS=$DIRS_OUT/${JUDGE}_dirs.npz par "int_${JUDGE}_r100" python "$REPO_DIR/40_probe_conv.py"
  for spec in ${DOSE_SPECS//+/ }; do for v in $(echo ${spec#*=} | tr , ' '); do
    echo "== intervene $v"; INT_VDIR=${spec%%=*} INT_VER=$v STEP=intervene DIRS=$DIRS_OUT/${JUDGE}_dirs.npz par "int_${JUDGE}_$v" python "$REPO_DIR/40_probe_conv.py"
  done; done
  JUDGES=$JUDGE OUT_TAG=$JUDGE python "$REPO_DIR/40c_dose_summary.py" > "$RESULTS/dose_summary_$JUDGE.log" 2>&1 || rc=1
  tail -n 60 "$RESULTS/dose_summary_$JUDGE.log" ;;
avh_probe)
  AVH_EMB=${AVH_EMB:-$INT_ROOT/avh} python "$REPO_DIR/42_avh_layer_probe.py" > "$RESULTS/avh_probe.log" 2>&1 || rc=1; tail -n 5 "$RESULTS/avh_probe.log" ;;
*) echo "unknown MODE $MODE" >&2; exit 2 ;;
esac
echo "exit code $rc"; [ $rc = 0 ]
