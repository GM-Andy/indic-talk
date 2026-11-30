#!/bin/bash
# GPU job: (1) Synchformer gain-version logits and interventions, fixed (the first run failed because the
# English static reference looked for version r100; now REF_VER=g100), then (2) the gain-curve analysis
# (33b) on the 577-clip headline set, reading the judge scores bk-int-gain already left in IN_DIR.
# ~1 GPU-h on a 24 GB slice [estimate]; the Synchformer token dumps of the first run are reused.
#SBATCH --job-name=int_gain_re
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%x-%j.log
set -uo pipefail
REPO_DIR=${REPO_DIR:-${HPCQ_SCRIPT_DIR:-$(cd "$(dirname "$0")" && pwd)}}; export REPO_DIR
export WORK=${WORK:-/scratch/$USER/indicsync_v2}
export RESULTS=${RESULTS:-${HPCQ_OUT:-$REPO_DIR/results}}
export SAMPLE=${SAMPLE:-$REPO_DIR/results_hpc/judge_sample.csv}
export INT_ROOT=${INT_ROOT:-$WORK/internals}
export GAIN_DIR=${GAIN_DIR:-$WORK/versions_gain}
IN_DIR=${IN_DIR:-/scratch/$USER/hpcq/backlog/out/bk-int-gain}
export JW=${JW:-$WORK/software/judges} SY_DIR=${SY_DIR:-$WORK/software/Synchformer} LS_DIR=${LS_DIR:-$WORK/software/LatentSync}
export MPLCONFIGDIR=$WORK/cache/mpl HF_HOME=$WORK/cache/huggingface XDG_CACHE_HOME=$WORK/cache TORCH_HOME=$WORK/cache/torch
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$JW/pylib${PYTHONPATH:+:$PYTHONPATH}
export PATH=$WORK/bin:$PATH
mkdir -p "$RESULTS" "$MPLCONFIGDIR"
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n1); echo "GPU: $GPU_NAME"
case "$GPU_NAME" in *H200*) [ "${ALLOW_H200:-0}" = 1 ] || { echo "Refusing H200 (set ALLOW_H200=1)." >&2; exit 1; } ;; esac
if [ -n "${VENV:-}" ]; then source "$VENV/bin/activate"; else source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"; conda activate "${ENV_NAME:-indicsync2}"; fi
GV=g000,g050,g100,g150
REF_VER=g100 RESULTS=$RESULTS EMB_OUT=$INT_ROOT/synch_gain VERSIONS_DIR=$GAIN_DIR VERSIONS=$GV python "$REPO_DIR/31_synch_internals.py"; echo "synch rc $?"
# stage the inputs of 33b: the first run's judge scores and StableSyncNet gain embeddings, plus the new Synchformer CSVs
for f in judges_extra.csv syncnet_gain.csv; do [ -f "$IN_DIR/$f" ] && cp "$IN_DIR/$f" "$RESULTS/"; done
[ -f "$INT_ROOT/syncnet_gain.csv" ] && cp "$INT_ROOT/syncnet_gain.csv" "$RESULTS/"
[ -d "$IN_DIR/stable_gain" ] && ln -sfn "$IN_DIR/stable_gain" "$RESULTS/stable_gain"
python "$REPO_DIR/33b_gain_analyse.py" "$RESULTS" "$SAMPLE" ${BOOT:-1000}
echo "gain analysis exit $?"
