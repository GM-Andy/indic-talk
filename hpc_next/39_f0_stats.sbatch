#!/bin/bash
# CPU job: per-clip F0 and speech-rate statistics (39_f0_stats.py) for the matched-comparison test. ~3 s per clip.
#SBATCH --job-name=f0stats
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.log
set -uo pipefail
REPO_DIR=${REPO_DIR:-${HPCQ_SCRIPT_DIR:-$(cd "$(dirname "$0")" && pwd)}}
WORK=${WORK:-/scratch/$USER/indicsync_v2}; VENV=${VENV:-$WORK/envs/indicsync2}
PYLIB=${PYLIB:-$WORK/software/streams_pylib}; [ -d "$PYLIB" ] && export PYTHONPATH=$PYLIB${PYTHONPATH:+:$PYTHONPATH}
OUT=${RESULTS:-${HPCQ_OUT:-$REPO_DIR/results}}; mkdir -p "$OUT"
"$VENV/bin/python" "$REPO_DIR/39_f0_stats.py" "${SAMPLE:-$REPO_DIR/results_hpc/judge_sample.csv}" "${VERSIONS_DIR:-$WORK/versions}" "$OUT/f0_stats.csv" "${VERSION:-r100}" "${SHARD:-0/1}"
