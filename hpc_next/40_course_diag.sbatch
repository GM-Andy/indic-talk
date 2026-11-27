#!/bin/bash
# Course mini-cycle, diagnosis (research/course/PREREG_COURSE.md): normalisation, patching,
# attention and head interventions in SyncNet v2, StableSyncNet, Synchformer LRS3 on the
# 577-clip r100 crops. Inference only. JUDGES=syncnet,stable,synch (split across tasks to pack).
# ~8 GB GPU [estimate]; syncnet+stable ~2 h, synch ~1 h on one slice [estimate]. Smoke: LIMIT=2.
#SBATCH --job-name=course_diag
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=slurm-%x-%j.log
set -uo pipefail
CODE=${HPCQ_CODE:-$(cd "$(dirname "$0")/.." && pwd)}
export WORK=${WORK:-/scratch/$USER/indicsync_v2}
VENV=${VENV:-$WORK/envs/indicsync2}; SWD=${SWD:-$WORK/software}
VERSIONS_DIR=${VERSIONS_DIR:-$WORK/versions}
RESULTS=${RESULTS:-${HPCQ_OUT:-$CODE/course/results}}; RUN=${HPCQ_RUN:-$RESULTS}
export MPLCONFIGDIR=$WORK/cache/mpl HF_HOME=$WORK/cache/huggingface XDG_CACHE_HOME=$WORK/cache TORCH_HOME=$WORK/cache/torch
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PATH=$WORK/bin:$PATH
mkdir -p "$RESULTS" "$RUN/w" "$MPLCONFIGDIR"
source "$VENV/bin/activate"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1
W=$RUN/w
ln -sf "$SWD/syncnet_python/data/syncnet_v2.model" "$W/syncnet_v2.model"
ln -sf "$SWD/LatentSync/checkpoints/stable_syncnet.pt" "$W/stable_syncnet.pt"
SYP=$(find "$SWD/Synchformer/logs" -name '23-12-23T18-33-57.pt' | head -1)
ln -sf "$SYP" "$W/sy.pt"; cp "$(dirname "$SYP")/cfg-23-12-23T18-33-57.yaml" "$W/sy_cfg.yaml"
ls -laL "$W" | tail -4
cd "$CODE"
python course/diag.py --versions "$VERSIONS_DIR" --sample hpc_next/results_hpc/judge_sample.csv --sw "$SWD" --w "$W" \
  --out "$RESULTS" --judges "${JUDGES:-syncnet,stable,synch}" --limit "${LIMIT:-0}" 2>&1 | grep -v -i warning
exit "${PIPESTATUS[0]}"
