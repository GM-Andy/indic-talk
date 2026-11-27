#!/bin/bash
# GPU job (PREREG research/internals/PREREG_INTERNALS.md, I1 to I5): SyncNet v2 internals dump for
# r076, r100, r132 x mouth-motion gains 0, 0.5, 1, 1.5 (in memory, internals_lib.motion_gain), plus
# a random-init SyncNet control at r100; then the CPU analysis (decomposition, interventions, speed
# route, gain curve, layerwise CCA). StableSyncNet is analysed too if bk-embed's dumps exist.
# ~2 GPU-h on a 24 GB slice [estimate]; < 3 GB GPU RAM. Embeddings (~4 GB) stay in INT_ROOT.
# Smoke: LIMIT=3 (clips per language), BOOT=50. Resumable.
#SBATCH --job-name=int_syncnet
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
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
export EMB_OUT=$INT_ROOT/syncnet LIMIT=${LIMIT:-0}
NSH=${NSHARDS:-3}; pids=()
for i in $(seq 0 $((NSH - 1))); do SHARD=$i/$NSH OMP_NUM_THREADS=2 python "$REPO_DIR/30_internals_dump.py" > "$RESULTS/dump_$i.log" 2>&1 & pids+=($!); done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
for i in $(seq 0 $((NSH - 1))); do tail -n 2 "$RESULTS/dump_$i.log"; done
STB=${STABLE_EMB:-$WORK/backlog_emb/stable}; [ -d "$STB" ] && [ -n "$(ls -A "$STB" 2>/dev/null)" ] || STB=-
python "$REPO_DIR/30b_internals_analyse.py" "$EMB_OUT" "$STB" "$SAMPLE" "$VERSIONS_DIR" "$REPO_DIR/results_hpc/judges.csv" "$RESULTS" ${BOOT:-2000}
rc2=$?
cp "$RESULTS/internals_gain.csv" "$INT_ROOT/syncnet_gain.csv" 2>/dev/null
echo "exit codes: dump $rc analysis $rc2"; [ $rc = 0 ] && [ $rc2 = 0 ]
