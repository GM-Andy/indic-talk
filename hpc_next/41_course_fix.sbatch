#!/bin/bash
# Course fix arm (research/course/PREREG_COURSE.md). Needs the English training crops from
# hpc_next/29_e2e_syncnet.sbatch MODE=prep ($WORK/fix/train_crops, train_feats/extract_log_*.csv).
# MODE=train NORM=run|clip_conv SEED=0..2: course/train_fix.py (softmax objective, L=24 windows),
#   run dir $WORK/course/runs/<NORM>_s<SEED>. ~10 GB GPU [estimate], 3,000 steps ~1.5 h [estimate].
# MODE=eval RUNS=comma list: course/eval_fix.py on the 577 r100 crops (true, swap, motion gain
#   0.5 and 2); per-window embeddings of DUMP runs go to $WORK/course/emb (never to HPCQ_OUT).
# MODE=mtprep: fix 2 data from $WORK/mt_train (course/mt_prep.py). Then MODE=train with
#   CROPS_DIR=$WORK/course/mt/crops LOG_FILES=$WORK/course/mt/log.csv MANIFEST=$WORK/course/mt/mt_en.csv|mt_enja.csv
#   NORM=run SEED=0..2 TAG=_mt_en|_mt_enja (fine-tune, same steps, same total tracks per arm).
# Smoke: MODE=train STEPS=20 SAVE=10 TAG=_smoke, then MODE=eval LIMIT=2.
#SBATCH --job-name=course_fix
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=slurm-%x-%j.log
export PATH="${FFMPEG_BIN:-/scratch/tanmay.mohan.ug24/indicsync_v2/bin}:$PATH"
set -uo pipefail
CODE=${HPCQ_CODE:-$(cd "$(dirname "$0")/.." && pwd)}
export WORK=${WORK:-/scratch/$USER/indicsync_v2}
VENV=${VENV:-$WORK/envs/indicsync2}; SN=${SYNCNET_DIR:-$WORK/software/syncnet_python}
VERSIONS_DIR=${VERSIONS_DIR:-$WORK/versions}; FIXW=$WORK/fix; CW=$WORK/course
RESULTS=${RESULTS:-${HPCQ_OUT:-$CODE/course/results}}
export MPLCONFIGDIR=$WORK/cache/mpl XDG_CACHE_HOME=$WORK/cache TORCH_HOME=$WORK/cache/torch HF_HUB_OFFLINE=1 PATH=$WORK/bin:$PATH
mkdir -p "$RESULTS" "$CW/runs" "$MPLCONFIGDIR"
source "$VENV/bin/activate"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1
cd "$CODE"
if [ "${MODE:-train}" = mtprep ]; then  # fix 2 data: MultiTalk tracks -> crops + manifests (no GPU needed)
  python course/mt_prep.py --tracks "$WORK/mt_train/tracks" --lists "$WORK/mt_train/lists" \
    --meta hpc_next/results_hpc/multitalk_train.csv --out "$CW/mt" --limit "${LIMIT:-0}"
  exit $?
fi
if [ "${MODE:-train}" = train ]; then
  RUN=$CW/runs/${NORM:?}_s${SEED:?}${TAG:-}
  CROPS=${CROPS_DIR:-$FIXW/train_crops}
  LOGS=${LOG_FILES:-$(ls "$FIXW"/train_feats/extract_log_*.csv | paste -sd,)}
  # TRAINER=research/fix/eda_train.py with AUG=0|1: PREREG_SELECTIVE Part B (speedup trainer + dose augmentation)
  TR=${TRAINER:-course/train_fix.py}; XA=""; [ -n "${AUG:-}" ] && XA="--aug $AUG"
  [ -s "$RUN/final.pt" ] || python "$TR" $XA --crops "$CROPS" \
    --log "$LOGS" --manifest "${MANIFEST:-fix/manifest_train.csv}" \
    --exclude_speakers hpc_next/results_hpc/judge_sample.csv --syncnet_dir "$SN" --arm softmax --norm "$NORM" \
    --seed "$SEED" --L "${WIN_L:-24}" --steps "${STEPS:-3000}" --save_every "${SAVE:-250}" --workers "${NUM_WORKERS:-3}" \
    --out "$RUN" 2>&1 | grep -E "val|resumed|final|clips|Error|diverged|autocast|peak"
  rc=${PIPESTATUS[0]}
  cp "$RUN"/train_log.csv "$RESULTS/train_log_${NORM}_s${SEED}${TAG:-}.csv" 2>/dev/null
  exit $rc
fi
SAMPLE=$CW/sample_used.csv
[ -s "$SAMPLE" ] || python course/diag.py --versions "$VERSIONS_DIR" --sample hpc_next/results_hpc/judge_sample.csv \
  --sw "$WORK/software" --w /none --out "$CW" --judges none
RUNS_ARG=$(echo "${RUNS:?}" | tr ',' '\n' | sed "s|^\([a-z_]*_s[0-9]\)|$CW/runs/\1|" | paste -sd,)
python course/eval_fix.py --versions "$VERSIONS_DIR" --sample "$SAMPLE" --syncnet_dir "$SN" --runs "$RUNS_ARG" \
  --out "$CW/eval" --dump "${DUMP:-}" --limit "${LIMIT:-0}" 2>&1 | grep -v -i warning
rc=${PIPESTATUS[0]}
cp "$CW"/eval/eval_*.csv "$SAMPLE" "$RESULTS/" 2>/dev/null
exit $rc
