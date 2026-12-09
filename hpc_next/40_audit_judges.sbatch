#!/bin/bash
# Experiment 3 audit table (research/audit/audit_judges.py): every judge on real clips, inserted
# offsets (0, +-1, +-3, +-5, +-10 frames), other-speaker and same-speaker audio.
# Runs as a backlog task (hpcq worker, any GPU incl. H200) or as an sbatch job.
# Env: TABLE (default research/audit/tables/audit_hpc.csv), SHARD i/k, LIMIT (clips per dataset x lang),
#      JUDGES (comma list, default all), SHIFTS (comma list), OUT_NAME. Resumable. ~20 s per clip [estimate].
#SBATCH --job-name=audit_judges
#SBATCH --account=general
#SBATCH --qos=general
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%j.log
export PATH="${FFMPEG_BIN:-/scratch/tanmay.mohan.ug24/indicsync_v2/bin}:$PATH"
set -uo pipefail
REPO_DIR=${REPO_DIR:-${HPCQ_SCRIPT_DIR:-$(cd "$(dirname "$0")" && pwd)}}
CODE=${HPCQ_CODE:-$REPO_DIR/..}
export WORK=${WORK:-/scratch/$USER/indicsync_v2}
SOFT=${SOFT:-$WORK/software}
JW=${JW:-$SOFT/judges}
OUT=${OUT:-${HPCQ_OUT:-$WORK/audit_out}}
TABLE=${TABLE:-$CODE/research/audit/tables/audit_hpc.csv}
export MPLCONFIGDIR=$WORK/cache/mpl HF_HOME=$WORK/cache/huggingface XDG_CACHE_HOME=$WORK/cache TORCH_HOME=$WORK/cache/torch
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH=$JW/pylib${PYTHONPATH:+:$PYTHONPATH}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
mkdir -p "$OUT" "$MPLCONFIGDIR"
source "${VENV:-$WORK/envs/indicsync2}/bin/activate"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader || true

W=$WORK/rep_weights; mkdir -p "$W"
pick() { for p in "$@"; do [ -s "$p" ] && { echo "$p"; return 0; }; done; return 1; }
ln -sf "$(pick "$SOFT/syncnet_python/data/syncnet_v2.model" "$WORK/syncnet_v2.model")" "$W/syncnet_v2.model" || true
ln -sf "$(pick "$SOFT/syncnet_python/detectors/s3fd/weights/sfd_face.pth" "$WORK/sfd_face.pth")" "$W/sfd_face.pth" || true
ln -sf "$(pick "$SOFT/LatentSync/checkpoints/stable_syncnet.pt")" "$W/stable_syncnet.pt" || true
for f in syncnet_v2.model sfd_face.pth stable_syncnet.pt; do [ -s "$W/$f" ] || { echo "MISSING $f" >&2; exit 2; }; done

OUT_NAME=${OUT_NAME:-audit_$(echo "${SHARD:-0/1}" | tr / of)}
python "$CODE/research/audit/audit_judges.py" --table "$TABLE" --out "$OUT/$OUT_NAME.csv" \
    --sw "$SOFT" --w "$W" --jw "$JW" --hpcnext "$CODE/hpc_next" --shard "${SHARD:-0/1}" \
    --limit "${LIMIT:-0}" ${JUDGES:+--judges "$JUDGES"} ${SHIFTS:+--shifts "$SHIFTS"}
rc=$?
python - "$OUT/$OUT_NAME.csv" <<'PY'
import sys, pandas as pd
d = pd.read_csv(sys.argv[1], dtype={"error": str})
print("clips", d[d.judge == "timing"].uid.nunique(), "| rows", len(d))
print(d.groupby("judge").apply(lambda g: f"{g.score.notna().mean():.3f} ok, err: {g.error.dropna().astype(str).str[:60].value_counts().head(2).to_dict()}").to_string())
t = d[d.judge == "timing"].score
print("sec/clip median", t.median())
PY
exit $rc
