#!/bin/bash
# GPU job: StableSyncNet clip-length test (38_stable_window.py), TalkVid r100 clips cut to 2.6 s, 3.9 s, 5.2 s and full length.
# video-only edits of each in-sync r100 clip, plus one swap negative per edit, three judges.
# One shard needs ~7 GB GPU and 4 CPUs, so 6 shards pack on one H200 or one per 24 GB slice.
# Cost [estimate]: ~6 s per clip x condition x 2 pairs; 604 clips x 26 conditions ~ 26 h of one
# lane, so SHARD=i/6 lanes take ~4.5 h each. Resumable: rerun the same SHARD to continue.
# Offline. Needs pyworld for the a_f0_*, a_formant_*, a_world_null rows (hpcq/login/streams_setup.sh);
# without it those rows carry "pyworld missing" and are retried on the next run.
# Smoke: LIMIT=2 CONDS=a_null,a_voc8,a_f0_flat,v_null,v_res56
#SBATCH --job-name=stablewin
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=slurm-%x-%j.log
set -uo pipefail
CONDA_SH=${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}
ENV_NAME=${ENV_NAME:-indicsync2}
REPO_DIR=${REPO_DIR:-${HPCQ_SCRIPT_DIR:-$(cd "$(dirname "$0")" && pwd)}}
export REPO_DIR
export WORK=${WORK:-/scratch/$USER/indicsync_v2}
export RESULTS=${RESULTS:-${HPCQ_OUT:-$REPO_DIR/results}}
export SY_CKPT=${SY_CKPT:-23-12-23T18-33-57}
export LS_DIR=${LS_DIR:-$WORK/software/LatentSync}
export SY_DIR=${SY_DIR:-$WORK/software/Synchformer}
export SYNCNET_PY=${SYNCNET_PY:-$REPO_DIR/syncnet_kaggle_bridge.py}
export SYNCNET_PY_DIR=${SYNCNET_PY_DIR:-$WORK/software/syncnet_python}
export SAMPLE=${SAMPLE:-$REPO_DIR/results_hpc/judge_sample.csv}
export SHARD=${SHARD:-0/1} LIMIT=${LIMIT:-0} SEED=${SEED:-0} N_SWAP=${N_SWAP:-1} VERSION=${VERSION:-r100}
SHTAG=$(echo "$SHARD" | tr / of)
export BRIDGE_TMP=${BRIDGE_TMP:-${HPCQ_RUN:-$WORK/tmp_streams}/bridge_$SHTAG}
export STREAM_TMP=${STREAM_TMP:-${HPCQ_RUN:-$WORK/tmp_streams}/tmp_$SHTAG}
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-$WORK/cache/xdg} MPLCONFIGDIR=${MPLCONFIGDIR:-$WORK/cache/mpl}
export TORCH_HOME=${TORCH_HOME:-$WORK/cache/torch} NUMBA_CACHE_DIR=${NUMBA_CACHE_DIR:-$WORK/cache/numba}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
PYLIB=${PYLIB:-$WORK/software/streams_pylib}
[ -d "$PYLIB" ] && export PYTHONPATH=$PYLIB${PYTHONPATH:+:$PYTHONPATH}
export PATH=$WORK/bin:$PATH
mkdir -p "$RESULTS" "$BRIDGE_TMP" "$STREAM_TMP" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$TORCH_HOME" "$NUMBA_CACHE_DIR"
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1); echo "GPU: $GPU_NAME"
case "$GPU_NAME" in *H200*) [ "${ALLOW_H200:-0}" = 1 ] || { echo "Refusing H200 (set ALLOW_H200=1)." >&2; exit 1; } ;; esac
if [ -n "${VENV:-}" ]; then source "$VENV/bin/activate"; else source "$CONDA_SH"; conda activate "$ENV_NAME"; fi
command -v ffmpeg >/dev/null || { echo "ffmpeg not on PATH" >&2; exit 2; }
[ -s "$SYNCNET_PY" ] || { echo "missing $SYNCNET_PY" >&2; exit 2; }
export JUDGE_LIB=$STREAM_TMP/judge_lib.py
sed -n "/^python - <<'PY'$/,/^syncnet_score = hook()$/p" "$REPO_DIR/08_judges.sbatch" | sed 1d > "$JUDGE_LIB"
tail -n1 "$JUDGE_LIB" | grep -q '^syncnet_score = hook()$' || { echo "could not extract judge lib" >&2; exit 2; }
(while true; do nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader; sleep 60; done) \
    > "$RESULTS/gpumem_streams_${SHTAG}_${SLURM_JOB_ID:-local}.log" 2>&1 &
SMI_PID=$!
python "$REPO_DIR/38_stable_window.py"; rc=$?
kill $SMI_PID 2>/dev/null
# RESULTS may be a stable scratch dir (resume across task ids); ship a copy to the queue output too
if [ -n "${HPCQ_OUT:-}" ] && [ "$RESULTS" != "$HPCQ_OUT" ]; then mkdir -p "$HPCQ_OUT"; cp "$RESULTS"/stable_window*.csv "$HPCQ_OUT/" 2>/dev/null; fi
rm -rf "$STREAM_TMP"/*.mp4 "$STREAM_TMP"/*.wav "$BRIDGE_TMP" 2>/dev/null
exit $rc
