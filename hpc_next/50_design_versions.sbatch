#!/bin/bash
# Materialise MultiTalk clips as versions (50_design_versions.py) for the six extra judges.
# S3FD on a GPU slice if one is given, else CPU (~10 s per clip on CPU [estimate]).
# Writes $WORK/design_versions/<uid>/{r100,swap}.{mp4,wav}; the last shard writes DONE_<k>.
#SBATCH --job-name=design_versions
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=slurm-%x-%j.log
set -uo pipefail
REPO_DIR=${REPO_DIR:-${HPCQ_SCRIPT_DIR:-$(cd "$(dirname "$0")" && pwd)}}
WORK=${WORK:-/scratch/$USER/indicsync_v2}
VENV=${VENV:-$WORK/envs/indicsync2}
export SW=${SW:-$WORK/software} OUT_VERSIONS=${OUT_VERSIONS:-$WORK/design_versions} SHARD=${SHARD:-0/1}
export CLIP_TABLE=${CLIP_TABLE:-$REPO_DIR/results_hpc/design_manifest.csv}
if [ -z "${CLIPS:-}" ]; then
  for c in "$WORK/clips" "$WORK/multitalk" /scratch/rohan.gupta.ug24/indicsync_v2/clips; do
    ls "$c"/*.mp4 >/dev/null 2>&1 && { CLIPS=$c; break; }
  done
fi
export CLIPS=${CLIPS:-$WORK/clips}; export CLIP_DIRS=${CLIP_DIRS:-$WORK/clips:$WORK/vb2/clips_flat:/scratch/rohan.gupta.ug24/indicsync_v2/clips:$WORK/multitalk:$WORK/bil1_clips:$WORK/bil2_clips}; echo "CLIPS=$CLIPS (CLIP_DIRS=${CLIP_DIRS:-$CLIPS})"
for f in "$SW/syncnet_python/detectors/s3fd/weights/sfd_face.pth" "$WORK/sfd_face.pth"; do [ -s "$f" ] && export SFD=$f && break; done
export PATH=$WORK/bin:$PATH OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MPLCONFIGDIR=$WORK/cache/mpl
command -v ffmpeg >/dev/null || { echo "ffmpeg not on PATH" >&2; exit 2; }
if command -v nvidia-smi >/dev/null; then
  G=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1); echo "GPU: $G"
  case "$G" in *H200*) [ "${ALLOW_H200:-0}" = 1 ] || { echo "Refusing H200 (set ALLOW_H200=1)." >&2; exit 1; } ;; esac
fi
"$VENV/bin/python" "$REPO_DIR/50_design_versions.py"; rc=$?
[ -n "${HPCQ_OUT:-}" ] && cp "$OUT_VERSIONS"/design_manifest*.csv "$HPCQ_OUT/" 2>/dev/null
k=$(echo "$SHARD" | cut -d/ -f2)
if [ $rc = 0 ]; then
  if [ "$k" = 1 ]; then date > "$OUT_VERSIONS/DONE_1"
  elif [ "$(ls "$OUT_VERSIONS"/design_manifest_*of"$k".csv 2>/dev/null | wc -l)" -ge "$k" ]; then date > "$OUT_VERSIONS/DONE_$k"; fi
fi
exit $rc
