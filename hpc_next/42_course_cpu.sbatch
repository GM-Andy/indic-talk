#!/bin/bash
# Course centrepieces on CPU (research/course/PREREG_COURSE.md), from saved SyncNet embeddings.
# WHAT=decide: course/decide.py (evidence model, fixed budget, SPRT, PonderNet halting; seeds 0-2).
# WHAT=erase:  course/erase.py (motion-direction erasure, LEACE, random and variance controls).
# Inputs: $WORK/course/eval/emb/pretrained_run (bk-course-eval-pre), $WORK/fix/train_feats (prep).
#SBATCH --job-name=course_cpu
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=slurm-%x-%j.log
export PATH="${FFMPEG_BIN:-/scratch/tanmay.mohan.ug24/indicsync_v2/bin}:$PATH"   # static ffmpeg lives here; compute nodes have none
set -uo pipefail
CODE=${HPCQ_CODE:-$(cd "$(dirname "$0")/.." && pwd)}
export WORK=${WORK:-/scratch/$USER/indicsync_v2}
VENV=${VENV:-$WORK/envs/indicsync2}; CW=$WORK/course
RESULTS=${RESULTS:-${HPCQ_OUT:-$CODE/course/results}}
export MPLCONFIGDIR=$WORK/cache/mpl XDG_CACHE_HOME=$WORK/cache OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
mkdir -p "$RESULTS"
source "$VENV/bin/activate"
cd "$CODE"
case "${WHAT:?}" in
  decide) python course/decide.py --train "$WORK/fix/train_feats" --eval "$CW/eval/emb/pretrained_run" \
            --sample "$CW/sample_used.csv" --manifest fix/manifest_train.csv \
            --exclude hpc_next/results_hpc/judge_sample.csv --out "$RESULTS" --seeds "${SEEDS:-0,1,2}" ;;
  erase)  python course/erase.py --emb "$CW/eval/emb/pretrained_run" --sample "$CW/sample_used.csv" --out "$RESULTS"
          python course/erase_ci.py --scores "$RESULTS/erase_scores.csv" --out "$RESULTS" --B 2000 \
            --conds stock,leace,motion_1,motion_2,motion_4,motion_8,varpc_1,varpc_2,varpc_4,varpc_8,mperp_2,mperp_4,mperp_8,vperp_2,vperp_4,vperp_8,rand_4 ;;
esac
