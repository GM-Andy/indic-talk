#!/bin/bash
# End-to-end SyncNet v2 fine-tune (prereg research/fix/PREREG_E2E.md). Low priority: fix phase,
# runs only after the diagnosis gate (backlog `needs` $WORK/fix/GO_FIX).
# MODE=prep: S3FD crops of the English training clips ($WORK/fix/train_raw, from
#   hpcq/login/syncfix_train_download.sh) -> $WORK/fix/train_crops (+ pretrained embeddings).
#   Shard with SHARD/NSHARDS. ~2 s per clip on a GPU [estimate] -> 2,766 clips ~1.5 h on 1 shard.
# MODE=run: ARM=pretrained|contrastive|softmax|softmax_decor, SEED, TRAINABLE=all|visual|audio (PREREG_FRONTEND). Trains (not for pretrained),
#   then extracts SyncNet embeddings of the 604 judge_sample clips at r076, r100, r132 with the
#   checkpoint, then scores on CPU (fix/analyse.py on r100, fix/dose.py over rates).
#   Memory [estimate]: batch 16 clips x 16 windows ~8 to 12 GB in bf16, so up to 8 runs per H200.
#   Time [estimate]: 3,000 steps ~1.5 h + eval 3 x 604 clips ~1 h. Resumable at every stage.
# Smoke: MODE=run ARM=softmax_decor STEPS=20 SAVE=10 LIMIT=3 SCORE=0.
# Videos, crops and weights stay under $WORK; only CSV/JSON/logs go to $HPCQ_OUT.
#SBATCH --job-name=e2e_syncnet
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=slurm-%x-%j.log
set -uo pipefail
MODE=${MODE:-run}
CODE=${HPCQ_CODE:-$(cd "$(dirname "$0")/.." && pwd)}
export WORK=${WORK:-/scratch/$USER/indicsync_v2}
VENV=${VENV:-$WORK/envs/indicsync2}
SYNCNET_DIR=${SYNCNET_DIR:-$WORK/software/syncnet_python}
VERSIONS_DIR=${VERSIONS_DIR:-$WORK/versions}
FIXW=${FIXW:-$WORK/fix}
RESULTS=${RESULTS:-${HPCQ_OUT:-$CODE/fix/results/e2e}}
MANIFEST_TRAIN=${MANIFEST_TRAIN:-$CODE/fix/manifest_train.csv}
EVAL_MANIFEST=${EVAL_MANIFEST:-$CODE/hpc_next/results_hpc/judge_sample.csv}
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-$WORK/cache/xdg} MPLCONFIGDIR=${MPLCONFIGDIR:-$WORK/cache/mpl}
export TORCH_HOME=${TORCH_HOME:-$WORK/cache/torch} HF_HUB_OFFLINE=1 PATH=$WORK/bin:$PATH
mkdir -p "$RESULTS" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$FIXW"

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1); echo "GPU: $GPU_NAME"
case "$GPU_NAME${SLURM_JOB_PARTITION:-}" in *H200*|*h200*) [ "${ALLOW_H200:-0}" = 1 ] || { echo "Refusing H200 (set ALLOW_H200=1)." >&2; exit 1; } ;; esac
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python - <<'EOF' || exit 2
import importlib.util, sys
miss = [m for m in ("torch", "cv2", "scipy", "pandas", "python_speech_features") if importlib.util.find_spec(m) is None]
sys.exit(f"missing modules (no internet on compute nodes; install on the login node): {miss}" if miss else 0)
EOF
command -v ffmpeg >/dev/null || { echo "no ffmpeg on PATH (expected in $WORK/bin)" >&2; exit 2; }
[ -s "$SYNCNET_DIR/data/syncnet_v2.model" ] && [ -s "$SYNCNET_DIR/detectors/s3fd/weights/sfd_face.pth" ] \
  || { echo "missing SyncNet or S3FD weights in $SYNCNET_DIR" >&2; exit 2; }
cd "$CODE/fix" || exit 2

if [ "$MODE" = prep ]; then
  [ -f "$FIXW/train_raw/DONE" ] || { echo "training clips not downloaded ($FIXW/train_raw/DONE)" >&2; exit 3; }
  python extract.py --clips_dir "$FIXW/train_raw" --out "$FIXW/train_feats" --syncnet_dir "$SYNCNET_DIR" \
    --mp_model /none --save_crops "$FIXW/train_crops" --resume --shard "${SHARD:-0}" --nshards "${NSHARDS:-1}" \
    ${LIMIT:+--limit $LIMIT} | grep -c "'ok': True" | sed 's/^/clips ok this run: /'
  cp "$FIXW"/train_feats/extract_log_*.csv "$RESULTS/"
  exit 0
fi

: "${ARM:?set ARM=pretrained|contrastive|softmax|softmax_decor}"
SEED=${SEED:-0}
TRAINABLE=${TRAINABLE:-all}; TAG=${ARM}; [ "$TRAINABLE" = all ] || TAG=${ARM}-${TRAINABLE}
RUN=${RUN_DIR:-$FIXW/e2e/${TAG}_s${SEED}${SMOKE_TAG:-}}
mkdir -p "$RUN"
W_ARG=()
if [ "$ARM" != pretrained ]; then
  if [ ! -s "$RUN/final.pt" ]; then
    python e2e_syncnet.py --crops "$FIXW/train_crops" --log "$(ls "$FIXW"/train_feats/extract_log_*.csv | paste -sd,)" \
      --manifest "$MANIFEST_TRAIN" --exclude_speakers "$EVAL_MANIFEST" --syncnet_dir "$SYNCNET_DIR" \
      --arm "$ARM" --seed "$SEED" --out "$RUN" --steps "${STEPS:-3000}" --bs "${BS:-16}" --L "${WIN_L:-16}" \
      --save_every "${SAVE:-250}" --workers "${NUM_WORKERS:-5}" --trainable "$TRAINABLE" 2>&1 | tee -a "$RUN/train.out" | grep -E "val|resumed|final|clips|Error|diverged"
    [ "${PIPESTATUS[0]}" = 0 ] || { cp "$RUN/train_log.csv" "$RESULTS/" 2>/dev/null; echo "training failed" >&2; exit 4; }
  fi
  cp "$RUN/train_log.csv" "$RUN/split.csv" "$RESULTS/"
  W_ARG=(--weights "$RUN/final.pt")
fi
for v in r076 r100 r132; do
  python extract.py --versions_dir "$VERSIONS_DIR" --versions "$v" --manifest "$EVAL_MANIFEST" \
    --out "$RUN/feats/$v" --syncnet_dir "$SYNCNET_DIR" --mp_model /none --resume "${W_ARG[@]}" \
    ${LIMIT:+--limit $LIMIT} > "$RUN/extract_$v.out" 2>&1 || { tail -5 "$RUN/extract_$v.out"; exit 5; }
  cp "$RUN/feats/$v/extract_log_0.csv" "$RESULTS/extract_log_$v.csv"
done
[ "${SCORE:-1}" = 1 ] || { echo "smoke done"; exit 0; }
python analyse.py --feats "$RUN/feats/r100" --manifest "$EVAL_MANIFEST" --log "$RUN/feats/r100/extract_log_0.csv" \
  --K "${COHORT_K:-20}" --out "$RESULTS" > "$RUN/analyse.out" 2>&1 || { tail -5 "$RUN/analyse.out"; exit 6; }
python dose.py --feats_root "$RUN/feats" --manifest "$EVAL_MANIFEST" --out "$RESULTS" || exit 7
echo "done: ${TAG}_s${SEED} -> $RESULTS"
