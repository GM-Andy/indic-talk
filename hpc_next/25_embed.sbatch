#!/bin/bash
# GPU job: per-window SyncNet v2 and StableSyncNet embeddings for r076, r100, r132 of every
# sampled clip, then the CPU decomposition tests (prereg research/backlog/PREREG_EMBED.md).
# Step 1 SyncNet v2 via fix/extract.py (< 3 GB GPU), step 2 StableSyncNet via 25_embed_dump.py
# (~6 GB), step 3 25b_embed_analyse.py (CPU, ~10 min). ~1.5 GPU-h total [estimate].
# Embeddings (float16 npz, ~1 GB) stay on scratch in EMB_ROOT; only CSVs go to RESULTS.
# Resumable: existing npz files are skipped. Smoke: LIMIT=3 (clips per language).
#SBATCH --job-name=embed
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%x-%j.log
set -uo pipefail
CONDA_SH=${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}
ENV_NAME=${ENV_NAME:-indicsync2}
REPO_DIR=${REPO_DIR:-${HPCQ_SCRIPT_DIR:-$(cd "$(dirname "$0")" && pwd)}}
export REPO_DIR
CODE=${HPCQ_CODE:-$REPO_DIR/..}
export WORK=${WORK:-/scratch/$USER/indicsync_v2}
export VERSIONS_DIR=${VERSIONS_DIR:-$WORK/versions}
export RESULTS=${RESULTS:-${HPCQ_OUT:-$REPO_DIR/results}}
export EMB_ROOT=${EMB_ROOT:-$WORK/backlog_emb}
export SY_CKPT=${SY_CKPT:-23-12-23T18-33-57}
export LS_DIR=${LS_DIR:-$WORK/software/LatentSync}
export SY_DIR=${SY_DIR:-$WORK/software/Synchformer}
export SYNCNET_PY=${SYNCNET_PY:-$REPO_DIR/syncnet_kaggle_bridge.py}
export SYNCNET_PY_DIR=${SYNCNET_PY_DIR:-$WORK/software/syncnet_python}
export SAMPLE=${SAMPLE:-$REPO_DIR/results_hpc/judge_sample.csv}
export VERSIONS=${EMB_VERSIONS:-r076,r100,r132} LIMIT=${LIMIT:-0}
export BRIDGE_TMP=${BRIDGE_TMP:-${HPCQ_RUN:-$EMB_ROOT}/bridge}
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-$WORK/cache/xdg} MPLCONFIGDIR=${MPLCONFIGDIR:-$WORK/cache/mpl}
export TORCH_HOME=${TORCH_HOME:-$WORK/cache/torch} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PATH=$WORK/bin:$PATH
mkdir -p "$RESULTS" "$EMB_ROOT/syncnet" "$EMB_ROOT/stable" "$BRIDGE_TMP" "$XDG_CACHE_HOME" "$MPLCONFIGDIR"
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1); echo "GPU: $GPU_NAME"
case "$GPU_NAME" in *H200*) [ "${ALLOW_H200:-0}" = 1 ] || { echo "Refusing H200 (set ALLOW_H200=1)." >&2; exit 1; } ;; esac
if [ -n "${VENV:-}" ]; then source "$VENV/bin/activate"; else source "$CONDA_SH"; conda activate "$ENV_NAME"; fi
test -f "$SYNCNET_PY_DIR/data/syncnet_v2.model" || { echo "no syncnet_v2.model in $SYNCNET_PY_DIR/data" >&2; exit 3; }

# Sharding (27 Nov): SHARD=i/k splits both extraction steps by clip; SKIP_ANALYSIS=1 skips step 3 (a shard);
# ONLY_ANALYSIS=1 runs step 3 alone, after every shard has finished (task bk-embed).
SHARD=${SHARD:-0/1}; SH_I=${SHARD%%/*}; SH_K=${SHARD##*/}
if [ "${ONLY_ANALYSIS:-0}" != 1 ]; then
echo "== step 1: SyncNet v2 embeddings"
cd "$CODE/fix"
python extract.py --shard "$SH_I" --nshards "$SH_K" --versions_dir "$VERSIONS_DIR" --versions "$VERSIONS" --manifest "$SAMPLE" \
  --out "$EMB_ROOT/syncnet" --syncnet_dir "$SYNCNET_PY_DIR" --mp_model /none --resume \
  $( [ "$LIMIT" -gt 0 ] && echo "--limit $((LIMIT * 15))" ) > "$RESULTS/extract_syncnet.log" 2>&1
rc1=$?; tail -n 3 "$RESULTS/extract_syncnet.log"
cp "$EMB_ROOT"/syncnet/extract_log_*.csv "$RESULTS/" 2>/dev/null

echo "== step 2: StableSyncNet embeddings"
export JUDGE_LIB=$BRIDGE_TMP/judge_lib.py EMB_OUT=$EMB_ROOT/stable
sed -n "/^python - <<'PY'$/,/^syncnet_score = hook()$/p" "$REPO_DIR/08_judges.sbatch" | sed 1d > "$JUDGE_LIB"
tail -n1 "$JUDGE_LIB" | grep -q '^syncnet_score = hook()$' || { echo "could not extract judge lib" >&2; exit 2; }
python "$REPO_DIR/25_embed_dump.py"; rc2=$?

else rc1=0; rc2=0; fi
echo "== step 3: analysis (CPU)"
if [ "${SKIP_ANALYSIS:-0}" = 1 ]; then rc3=0; else
python "$REPO_DIR/25b_embed_analyse.py" "$EMB_ROOT" "$VERSIONS_DIR" "$SAMPLE" "$REPO_DIR/results_hpc" "$RESULTS" ${BOOT:-2000}
rc3=$?; fi
echo "exit codes: syncnet $rc1 stable $rc2 analysis $rc3"
[ $rc1 = 0 ] && [ $rc2 = 0 ] && [ $rc3 = 0 ]
