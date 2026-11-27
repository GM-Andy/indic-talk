#!/bin/bash
# hpcq wrapper for hpc_next/21_mfa_viseme.sh (MFA phones, features, then 19_viseme_match).
# Needs hpcq/login/viseme_setup.sh to have run once (MFA env and models; no internet on compute nodes).
# Env: PY, WORK, RESULTS (has viseme_windows.csv), OUT, NJ, DEVICE. CPU only.
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
export PATH="${FFMPEG_BIN:-/scratch/tanmay.mohan.ug24/indicsync_v2/bin}:$PATH"   # static ffmpeg lives here; compute nodes have none
set -euo pipefail
export WORK=${WORK:-/scratch/$USER/indicsync_v2}
export PY=${PY:-$WORK/envs/indicsync2/bin/python}
export HF_HOME=${HF_HOME:-$WORK/cache/huggingface} HF_HUB_OFFLINE=1
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-$WORK/cache/xdg} MPLCONFIGDIR=${MPLCONFIGDIR:-$WORK/cache/mpl}
export NJ=${NJ:-${SLURM_CPUS_PER_TASK:-4}} DEVICE=${DEVICE:-cpu}
export OUT=${OUT:-$HPCQ_OUT/viseme_mfa}
mkdir -p "$OUT"
bash "$HPCQ_CODE/hpc_next/21_mfa_viseme.sh"
ls -la "$OUT"
