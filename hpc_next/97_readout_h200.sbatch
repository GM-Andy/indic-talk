#!/bin/bash
# Cohort-normalised readout test (ArticSync repo fix/PREREG_READOUT.md): 95_encdesign_part.sbatch MODE=eval on one H200.
# Arms named NAME@MODE score checkpoint NAME with readout MODE (raw, center, z, rank; scripts/evaluate.py readout()).
#SBATCH --job-name=readout_h200
#SBATCH --account=h200_general
#SBATCH --qos=h200_general_qos
#SBATCH --partition=h200
#SBATCH --gres=gpu:nvidia_h200_nvl:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=150G
#SBATCH --time=12:00:00
set -euo pipefail
export MODE=eval OUT=${OUT:-${HPCQ_OUT:-/tmp}}
exec bash "${HPCQ_CODE:?}/hpc_next/95_encdesign_part.sbatch"
