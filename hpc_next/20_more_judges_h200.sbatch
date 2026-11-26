#!/bin/bash
# 20_more_judges.sbatch on one H200, with the H200 account and QOS (Tanmay's policy, 26 Nov 2026:
# H200 allowed for this project). Default 12 shards side by side; same outputs as the rtx run.
#SBATCH --job-name=indicsync_judges_extra_h200
#SBATCH --account=h200_general
#SBATCH --qos=h200_general_qos
#SBATCH --partition=h200
#SBATCH --gres=gpu:nvidia_h200_nvl:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=08:00:00
set -euo pipefail
export ALLOW_H200=1 NSHARDS=${NSHARDS:-12}
exec bash "${HPCQ_SCRIPT_DIR:-$(cd "$(dirname "$0")" && pwd)}/20_more_judges.sbatch"
