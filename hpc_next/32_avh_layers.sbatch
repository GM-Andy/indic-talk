#!/bin/bash
# GPU job (PREREG_INTERNALS.md, I9): AV-HuBERT layer sweep for the four AV-HuBERT judges, r100:
# lag-curve score, factors and swap AUC at every encoder layer. Needs judges_setup.sh weights.
# ~3 GPU-h [estimate]; hidden states (~10 GB float16) stay in INT_ROOT. Smoke: LIMIT=3 BOOT=50.
#SBATCH --job-name=int_avh
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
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
export EMB_OUT=$INT_ROOT/avh LIMIT=${LIMIT:-0}
python "$REPO_DIR/32_avh_layers.py"
