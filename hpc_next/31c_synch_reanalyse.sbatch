#!/bin/bash
# CPU job: re-run only the Synchformer analysis (31b) on the CSVs bk-int-synch left on scratch, now with the
# headline exclusions (ASD not_talking, face rate < 0.6), which the first analysis did not apply
# (594 clips instead of 577). Reads IN_DIR, writes synch_summary.json to RESULTS. A few minutes on 4 CPUs.
#SBATCH --job-name=int_synch_re
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%x-%j.log
set -uo pipefail
REPO_DIR=${REPO_DIR:-${HPCQ_SCRIPT_DIR:-$(cd "$(dirname "$0")" && pwd)}}
export WORK=${WORK:-/scratch/$USER/indicsync_v2}
export RESULTS=${RESULTS:-${HPCQ_OUT:-$REPO_DIR/results}}
IN_DIR=${IN_DIR:-/scratch/$USER/hpcq/backlog/out/bk-int-synch}
SAMPLE=${SAMPLE:-$REPO_DIR/results_hpc/judge_sample.csv}
mkdir -p "$RESULTS"
if [ -n "${VENV:-}" ]; then source "$VENV/bin/activate"; else source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"; conda activate "${ENV_NAME:-indicsync2}"; fi
ls "$IN_DIR" | head -20
python "$REPO_DIR/31b_synch_analyse.py" "$IN_DIR" "$SAMPLE" ${BOOT:-2000} "$RESULTS"
