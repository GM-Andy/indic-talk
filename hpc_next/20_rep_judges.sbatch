#!/bin/bash
# GPU job (rtx 24 GB slice): score MultiTalk clips already on scratch with
# replication/rep_judges.py (SyncNet v2, StableSyncNet, Synchformer crop + full frame,
# true and swapped audio). Cross-check arm for PREREG_REPLICATION.md: this is the older
# 11_multitalk.sh sample (en/ja/zh/hi, 127 each), not the preregistered 20-language sample.
# Offline: needs only files under $WORK/software. ~10 s per clip on a GPU [estimate].
# Queue: hpcq.py submit hpc_next/20_rep_judges.sbatch --target hpc5 --time 03:00:00
#        [--env CLIP_TABLE=... CLIPS=... LIMIT=3]
#SBATCH --job-name=rep_judges
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=slurm-%x-%j.log
export PATH="${FFMPEG_BIN:-/scratch/tanmay.mohan.ug24/indicsync_v2/bin}:$PATH"   # static ffmpeg lives here; compute nodes have none
set -uo pipefail

CONDA_SH=${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}
ENV_NAME=${ENV_NAME:-indicsync2}
REPO_DIR=${REPO_DIR:-${HPCQ_SCRIPT_DIR:-$(cd "$(dirname "$0")" && pwd)}}
CODE=${HPCQ_CODE:-$REPO_DIR/..}
WORK=${WORK:-/scratch/$USER/indicsync_v2}
SOFT=${SOFT:-$WORK/software}
CLIPS=${CLIPS:-$WORK/clips}
CLIP_TABLE=${CLIP_TABLE:-$CODE/hpc_next/results_hpc/multitalk_clips.csv}
OUT=${HPCQ_OUT:-$WORK/rep_out}
LIMIT=${LIMIT:-0}
SY_CKPT=${SY_CKPT:-23-12-23T18-33-57}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 XDG_CACHE_HOME=$WORK/cache TORCH_HOME=$WORK/cache/torch
mkdir -p "$OUT" "$WORK/cache"

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1); echo "GPU: $GPU_NAME"
case "$GPU_NAME" in *H200*) [ "${ALLOW_H200:-0}" = 1 ] || { echo "Refusing H200 (set ALLOW_H200=1)." >&2; exit 1; } ;; esac
if [ -n "${VENV:-}" ]; then source "$VENV/bin/activate"; else source "$CONDA_SH"; conda activate "$ENV_NAME"; fi
export MPLCONFIGDIR=$WORK/cache/mpl

# Collect weights into one dir, from where 02_env.sh put them.
W=$WORK/rep_weights; mkdir -p "$W"
pick() { for p in "$@"; do [ -s "$p" ] && { echo "$p"; return 0; }; done; return 1; }
ln -sf "$(pick "$SOFT/syncnet_python/data/syncnet_v2.model" "$WORK/syncnet_v2.model")" "$W/syncnet_v2.model" || true
ln -sf "$(pick "$SOFT/syncnet_python/detectors/s3fd/weights/sfd_face.pth" "$WORK/sfd_face.pth")" "$W/sfd_face.pth" || true
ln -sf "$(pick "$SOFT/LatentSync/checkpoints/stable_syncnet.pt")" "$W/stable_syncnet.pt" || true
ln -sf "$(pick "$SOFT/Synchformer/logs/sync_models/$SY_CKPT/$SY_CKPT.pt")" "$W/sy.pt" || true
ln -sf "$(pick "$SOFT/Synchformer/logs/sync_models/$SY_CKPT/cfg-$SY_CKPT.yaml")" "$W/sy_cfg.yaml" || true
miss=0
for f in syncnet_v2.model sfd_face.pth stable_syncnet.pt sy.pt sy_cfg.yaml; do
    [ -s "$W/$f" ] || { echo "MISSING weight: $f" >&2; miss=1; }
done
for d in syncnet_python LatentSync Synchformer; do
    [ -d "$SOFT/$d" ] || { echo "MISSING repo: $SOFT/$d" >&2; miss=1; }
done
[ $miss = 0 ] || { echo "Run 02_env.sh on the login node (it has internet) first." >&2; exit 2; }

# The 11_multitalk.sh table -> the sample format rep_judges.py reads.
SAMPLE=$OUT/rep_sample_hpc.csv
OUT_NAME=${OUT_NAME:-judges_hpc_multitalk}   # SAMPLE_IN: a ready rep_judges sample (e.g. the yield audit)
if [ -n "${SAMPLE_IN:-}" ]; then cp "$SAMPLE_IN" "$SAMPLE"; else
python - "$CLIP_TABLE" "$SAMPLE" <<'PY'
import sys, pandas as pd
t = pd.read_csv(sys.argv[1])
t = t[t.dataset.eq("multitalk")] if "dataset" in t else t
s = pd.DataFrame(dict(uid=t.uid, lang=t.group, tier=1, n_target=9999,
                      youtube_id=t.url.str.extract(r"v=([\w-]+)")[0]))
s["rank"] = s.groupby("lang").cumcount()
s.to_csv(sys.argv[2], index=False)
print(s.groupby("lang").size().to_dict())
PY
fi

python "$CODE/replication/rep_judges.py" --clips "$CLIPS" --sample "$SAMPLE" \
    --out "$OUT/$OUT_NAME.csv" --sw "$SOFT" --w "$W" --limit "$LIMIT" --shard "${SHARD:-0/1}"
echo "rows: $(($(wc -l < "$OUT/$OUT_NAME.csv") - 1))"
grep -c ",timing," "$OUT/$OUT_NAME.csv" | sed 's/^/clips scored: /'
