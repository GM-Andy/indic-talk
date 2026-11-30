#!/bin/bash
# CPU job: joint speed edits of aligned design clips (56_design_speed.py). Needs design_versions_v2 and ffmpeg.
#SBATCH --job-name=design_speed
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.log
set -uo pipefail
REPO_DIR=${REPO_DIR:-${HPCQ_SCRIPT_DIR:-$(cd "$(dirname "$0")" && pwd)}}
WORK=${WORK:-/scratch/$USER/indicsync_v2}; VENV=${VENV:-$WORK/envs/indicsync2}
export PATH=$WORK/bin:$PATH
command -v ffmpeg >/dev/null || { echo "ffmpeg not on PATH" >&2; exit 2; }
export VERSIONS_DIR=${VERSIONS_DIR:-$WORK/design_versions_v2} SAMPLE=${SAMPLE:-$REPO_DIR/results_hpc/design_manifest_tvmt_dev.csv}
"$VENV/bin/python" "$REPO_DIR/56_design_speed.py"
