#!/bin/bash
# CPU job: materialise stream edits + swap negatives as versions for the six extra judges
# (29_materialise.py). No GPU. ~4 s per clip x condition [estimate]; 604 clips x 27 conditions
# ~ 18 CPU-h, so run SHARD=i/k tasks (k = 8 gives ~2.5 h each on 1 to 2 CPUs). ~8 GB on scratch.
# Needs pyworld (hpcq/login/streams_setup.sh) for the WORLD edits.
#SBATCH --job-name=materialise
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --output=slurm-%x-%j.log
set -uo pipefail
REPO_DIR=${REPO_DIR:-${HPCQ_SCRIPT_DIR:-$(cd "$(dirname "$0")" && pwd)}}
WORK=${WORK:-/scratch/$USER/indicsync_v2}
VENV=${VENV:-$WORK/envs/indicsync2}
export SRC_VERSIONS=${SRC_VERSIONS:-$WORK/versions} OUT_VERSIONS=${OUT_VERSIONS:-$WORK/bk_versions}
export SAMPLE=${SAMPLE:-$REPO_DIR/results_hpc/judge_sample.csv} SHARD=${SHARD:-0/1}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} NUMBA_CACHE_DIR=$WORK/cache/numba MPLCONFIGDIR=$WORK/cache/mpl
PYLIB=${PYLIB:-$WORK/software/streams_pylib}; [ -d "$PYLIB" ] && export PYTHONPATH=$PYLIB${PYTHONPATH:+:$PYTHONPATH}
export PATH=$WORK/bin:$PATH
mkdir -p "$OUT_VERSIONS" "$NUMBA_CACHE_DIR"
command -v ffmpeg >/dev/null || { echo "ffmpeg not on PATH" >&2; exit 2; }
"$VENV/bin/python" "$REPO_DIR/29_materialise.py"; rc=$?
[ -n "${HPCQ_OUT:-}" ] && cp "$OUT_VERSIONS"/manifest_*.csv "$HPCQ_OUT/" 2>/dev/null
[ $rc = 0 ] && n=$(echo "$SHARD" | cut -d/ -f2) && [ "$(ls "$OUT_VERSIONS"/manifest_*of"$n".csv 2>/dev/null | wc -l)" -ge "$n" ] && date > "$OUT_VERSIONS/DONE_$n"
exit $rc
