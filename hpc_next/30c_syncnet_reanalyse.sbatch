#!/bin/bash
# CPU job: re-run only the SyncNet / StableSyncNet internals analysis (30b) on the dumps bk-int-syncnet
# left under INT_ROOT, now with the headline exclusions (577 clips instead of 602). No GPU, ~1 h.
#SBATCH --job-name=int_sn_re
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=slurm-%x-%j.log
set -uo pipefail
REPO_DIR=${REPO_DIR:-${HPCQ_SCRIPT_DIR:-$(cd "$(dirname "$0")" && pwd)}}; export REPO_DIR
export WORK=${WORK:-/scratch/$USER/indicsync_v2}
export VERSIONS_DIR=${VERSIONS_DIR:-$WORK/versions}
export RESULTS=${RESULTS:-${HPCQ_OUT:-$REPO_DIR/results}}
SAMPLE=${SAMPLE:-$REPO_DIR/results_hpc/judge_sample.csv}
INT_ROOT=${INT_ROOT:-$WORK/internals}; EMB_OUT=$INT_ROOT/syncnet
export MPLCONFIGDIR=$WORK/cache/mpl XDG_CACHE_HOME=$WORK/cache
mkdir -p "$RESULTS" "$MPLCONFIGDIR"
if [ -n "${VENV:-}" ]; then source "$VENV/bin/activate"; else source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"; conda activate "${ENV_NAME:-indicsync2}"; fi
STB=${STABLE_EMB:-$WORK/backlog_emb/stable}; [ -d "$STB" ] && [ -n "$(ls -A "$STB" 2>/dev/null)" ] || STB=-
ls "$EMB_OUT" | head -5
python "$REPO_DIR/30b_internals_analyse.py" "$EMB_OUT" "$STB" "$SAMPLE" "$VERSIONS_DIR" "$REPO_DIR/results_hpc/judges.csv" "$RESULTS" ${BOOT:-2000}
rc=$?; cp "$RESULTS/internals_gain.csv" "$INT_ROOT/syncnet_gain_excl.csv" 2>/dev/null; echo "analysis exit $rc"; exit $rc
