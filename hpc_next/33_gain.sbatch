#!/bin/bash
# GPU job (PREREG_INTERNALS.md, I4): mouth-motion gain transfer function for every judge.
# Step 1 writes gain versions (alpha 0, 0.5, 1, 1.5; audio untouched) to GAIN_DIR; step 2 scores
# the six extra judges (20_more_judges.py, shift 0); step 3 StableSyncNet embeddings
# (25_embed_dump.py via the 08 judge lib); step 4 Synchformer LRS3 + AudioSet logits
# (31_synch_internals.py); step 5 33b_gain_analyse.py (CPU). SyncNet v2 gains come from 30.
# ~5 GPU-h [estimate]; gain videos (~6 GB) stay on scratch. Smoke: LIMIT=3 BOOT=50.
#SBATCH --job-name=int_gain
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --output=slurm-%x-%j.log
set -uo pipefail
REPO_DIR=${REPO_DIR:-${HPCQ_SCRIPT_DIR:-$(cd "$(dirname "$0")" && pwd)}}; export REPO_DIR
CODE=${HPCQ_CODE:-$REPO_DIR/..}
export WORK=${WORK:-/scratch/$USER/indicsync_v2}
export VERSIONS_DIR=${VERSIONS_DIR:-$WORK/versions}
export RESULTS=${RESULTS:-${HPCQ_OUT:-$REPO_DIR/results}}
export SAMPLE=${SAMPLE:-$REPO_DIR/results_hpc/judge_sample.csv}
export INT_ROOT=${INT_ROOT:-$WORK/internals}
export JW=${JW:-$WORK/software/judges} SY_DIR=${SY_DIR:-$WORK/software/Synchformer} LS_DIR=${LS_DIR:-$WORK/software/LatentSync}
export SYNCNET_DIR=${SYNCNET_DIR:-$WORK/software/syncnet_python}
export MPLCONFIGDIR=$WORK/cache/mpl HF_HOME=$WORK/cache/huggingface XDG_CACHE_HOME=$WORK/cache TORCH_HOME=$WORK/cache/torch
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$JW/pylib${PYTHONPATH:+:$PYTHONPATH}
export PATH=$WORK/bin:$PATH
mkdir -p "$RESULTS" "$INT_ROOT" "$MPLCONFIGDIR"
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n1); echo "GPU: $GPU_NAME"
case "$GPU_NAME" in *H200*) [ "${ALLOW_H200:-0}" = 1 ] || { echo "Refusing H200 (set ALLOW_H200=1)." >&2; exit 1; } ;; esac
if [ -n "${VENV:-}" ]; then source "$VENV/bin/activate"; else source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"; conda activate "${ENV_NAME:-indicsync2}"; fi
(while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader; sleep 60; done) > "$RESULTS/gpumem_${SLURM_JOB_ID:-local}.log" 2>&1 &
export GAIN_DIR=${GAIN_DIR:-$WORK/versions_gain} LIMIT=${LIMIT:-0}
NSH=${NSHARDS:-4}; pids=()
for i in $(seq 0 $((NSH - 1))); do SHARD=$i/$NSH python "$REPO_DIR/33_gain_versions.py" > "$RESULTS/gainv_$i.log" 2>&1 & pids+=($!); done
for p in "${pids[@]}"; do wait "$p"; done; tail -qn1 "$RESULTS"/gainv_*.log
GV=$(echo "${GAINS:-0,0.5,1,1.5}" | tr ',' '\n' | awk '{printf "%sg%03d", (NR>1?",":""), $1*100+0.5}')
echo "gain versions: $GV"
JUDGES=${GAIN_JUDGES:-wav2lip_expert,avh_large_vsr,avh_base_en,avh_base_vox,avh_base_ja} N_CLIPS=$LIMIT VERSIONS_DIR=$GAIN_DIR VERSIONS=$GV SHIFTS=0 UIDS=$SAMPLE python "$REPO_DIR/20_more_judges.py" > "$RESULTS/extra.log" 2>&1; echo "extra judges rc $?"; tail -n 2 "$RESULTS/extra.log"
export SY_CKPT=${SY_CKPT:-23-12-23T18-33-57} SYNCNET_PY=${SYNCNET_PY:-$REPO_DIR/syncnet_kaggle_bridge.py} SYNCNET_PY_DIR=$SYNCNET_DIR
export BRIDGE_TMP=$INT_ROOT/bridge; mkdir -p "$BRIDGE_TMP"
export JUDGE_LIB=$BRIDGE_TMP/judge_lib.py
sed -n "/^python - <<'PY'$/,/^syncnet_score = hook()$/p" "$REPO_DIR/08_judges.sbatch" | sed 1d > "$JUDGE_LIB"
( [ "$LIMIT" -gt 0 ] || unset LIMIT; VERSIONS_DIR=$GAIN_DIR VERSIONS=$GV EMB_OUT=$RESULTS/stable_gain python "$REPO_DIR/25_embed_dump.py" ); echo "stable rc $?"
REF_VER=g100 EMB_OUT=$INT_ROOT/synch_gain VERSIONS_DIR=$GAIN_DIR VERSIONS=$GV python "$REPO_DIR/31_synch_internals.py"; echo "synch rc $?"
cp "$INT_ROOT/syncnet_gain.csv" "$RESULTS/" 2>/dev/null
python "$REPO_DIR/33b_gain_analyse.py" "$RESULTS" "$SAMPLE" ${BOOT:-1000}
