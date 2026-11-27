#!/bin/bash
# CPU array job plus a GPU per task for RIFE: build the Step 5 versions (see
# 07_interventions.py). Each shard takes every nshard-th sampled clip, so a killed
# task resumes where it stopped (finished versions are skipped).
# Estimate: ~30 s per clip (RIFE + warp + encode) -> 150 clips ~75 GPU-minutes.
# Submit: sbatch -p <GPU partition> --gres=gpu:1 --array=0-7 07_interventions.sbatch
#SBATCH --job-name=indicsync_int
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --array=0-7
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%A_%a.log
export PATH="${FFMPEG_BIN:-/scratch/tanmay.mohan.ug24/indicsync_v2/bin}:$PATH"   # static ffmpeg lives here; compute nodes have none

CONDA_SH=${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}   # TODO: adjust if conda lives elsewhere
ENV_NAME=${ENV_NAME:-indicsync2}
REPO_DIR=${REPO_DIR:-${HPCQ_SCRIPT_DIR:-$(cd "$(dirname "$0")" && pwd)}}
export REPO_DIR
export CLIP_TABLE=${CLIP_TABLE:-$REPO_DIR/../team_per_clip.csv}
export WORK=${WORK:-/scratch/$USER/indicsync_v2}
export CLIPS=${CLIPS:-$WORK/clips}
export RESULTS=${RESULTS:-$REPO_DIR/results}
export RIFE_DIR=${RIFE_DIR:-$WORK/software/Practical-RIFE}
mkdir -p "$RESULTS"
source "$CONDA_SH"; conda activate "$ENV_NAME"
export OMP_NUM_THREADS=1

python "$REPO_DIR/07_interventions.py" --shard "${SLURM_ARRAY_TASK_ID:-0}" \
    --nshard "${SLURM_ARRAY_TASK_COUNT:-1}" --qc 20
