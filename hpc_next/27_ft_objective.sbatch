#!/bin/bash
# Fix candidate (prereg research/backlog/PREREG_OBJECTIVE.md): fine-tune StableSyncNet with
# OBJ=bce|nce|nce_x and FT_SEED, then score the checkpoint on TalkVid exactly as the FT seeds are
# scored (08_judges, stable_syncnet, r076 r100 r132 r1null) plus swap negatives (22_swap_negatives,
# stable_syncnet only). One run: ~14 GB GPU at FT_BS=32 [estimate], 4-6 CPUs, ~3 h train +
# ~1 h scoring [estimate]. Resumable: training resumes from FT_OUT/last.pt, scoring skips done rows.
# Smoke: FT_STEPS=20 SAVE=10 SCORE=0.
#SBATCH --job-name=ft_obj
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=slurm-%x-%j.log
set -uo pipefail
: "${OBJ:?set OBJ=bce, nce or nce_x}"
CONDA_SH=${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}
ENV_NAME=${ENV_NAME:-indicsync2}
REPO_DIR=${REPO_DIR:-${HPCQ_SCRIPT_DIR:-$(cd "$(dirname "$0")" && pwd)}}
export REPO_DIR HPCQ_SCRIPT_DIR=${HPCQ_SCRIPT_DIR:-$REPO_DIR}
export WORK=${WORK:-/scratch/$USER/indicsync_v2}
export LS_DIR=${LS_DIR:-$WORK/software/LatentSync}
export FT_LISTS=${FT_LISTS:-/scratch/rohan.gupta.ug24/indicsync_v2/mt_train/lists}
export FT_SEED=${FT_SEED:-42} FT_STEPS=${FT_STEPS:-3000} FT_BS=${FT_BS:-32} SAVE=${SAVE:-500}
export NUM_WORKERS=${NUM_WORKERS:-5}
export FT_OUT=${FT_OUT:-$WORK/ft_objective/${OBJ}_s${FT_SEED}}
export RESULTS=${RESULTS:-${HPCQ_OUT:-$REPO_DIR/results}}
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-$WORK/cache/xdg} MPLCONFIGDIR=${MPLCONFIGDIR:-$WORK/cache/mpl}
export TORCH_HOME=${TORCH_HOME:-$WORK/cache/torch} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PATH=$WORK/bin:$PATH
mkdir -p "$RESULTS" "$FT_OUT" "$XDG_CACHE_HOME" "$MPLCONFIGDIR"
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1); echo "GPU: $GPU_NAME"
case "$GPU_NAME" in *H200*) [ "${ALLOW_H200:-0}" = 1 ] || { echo "Refusing H200 (set ALLOW_H200=1)." >&2; exit 1; } ;; esac
if [ -n "${VENV:-}" ]; then source "$VENV/bin/activate"; else source "$CONDA_SH"; conda activate "$ENV_NAME"; fi
for f in train_en val_en train_ja val_ja; do [ -s "$FT_LISTS/$f.txt" ] || { echo "missing $FT_LISTS/$f.txt" >&2; exit 2; }; done
[ -s "$LS_DIR/checkpoints/stable_syncnet.pt" ] || { echo "missing public StableSyncNet" >&2; exit 2; }

if [ ! -s "$FT_OUT/final.pt" ]; then
  python "$REPO_DIR/27_ft_objective.py" 2>&1 | tee -a "$FT_OUT/train.log" | grep -E "val|resumed|final|failed|Error|step [0-9]*00 " 
  [ "${PIPESTATUS[0]}" = 0 ] || { echo "training failed" >&2; exit 3; }
fi
cp "$FT_OUT/val.csv" "$RESULTS/val_${OBJ}_s${FT_SEED}.csv"
[ "${SCORE:-1}" = 1 ] || exit 0

NAME=judges_obj_${OBJ}_s${FT_SEED}
export CLIP_TABLE=${CLIP_TABLE:-$REPO_DIR/../team_per_clip_hpc.csv} CLIPS=${CLIPS:-$WORK/clips}
export SYNCNET_PY=${SYNCNET_PY:-$REPO_DIR/syncnet_kaggle_bridge.py} SYNCNET_PY_DIR=${SYNCNET_PY_DIR:-$WORK/software/syncnet_python}
export SY_DIR=${SY_DIR:-$WORK/software/Synchformer}
RES=${HPCQ_RUN:-$FT_OUT}/score; mkdir -p "$RES"; cp -n "$REPO_DIR/results_hpc/judge_sample.csv" "$RES/"
(RESULTS=$RES STABLE_CKPT=$FT_OUT/final.pt JUDGES=stable_syncnet JUDGES_NAME=$NAME \
   VERSIONS=r076,r100,r132,r1null bash "$REPO_DIR/08_judges.sbatch") || { echo "08 scoring failed" >&2; exit 4; }
cp "$RES/$NAME.csv" "$RESULTS/"
SW=${HPCQ_RUN:-$FT_OUT}/swap; mkdir -p "$SW"
(RESULTS=$SW STABLE_CKPT=$FT_OUT/final.pt JUDGES=stable_syncnet SWAP_TMP=$SW/tmp BRIDGE_TMP=$SW/bridge \
   bash "$REPO_DIR/22_swap_negatives.sbatch") || { echo "swap scoring failed" >&2; exit 5; }
cp "$SW/swap_negatives.csv" "$RESULTS/swap_${OBJ}_s${FT_SEED}.csv"
cp "$SW/swap_auc.csv" "$RESULTS/swap_auc_${OBJ}_s${FT_SEED}.csv" 2>/dev/null
echo "done: $NAME"
