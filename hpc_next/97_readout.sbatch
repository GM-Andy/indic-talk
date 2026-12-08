#!/bin/bash
# Cohort-normalised readout test on whatever partition hpcq asks for (97_readout_h200.sbatch is the H200 variant).
set -euo pipefail
export MODE=eval OUT=${OUT:-${HPCQ_OUT:-/tmp}}
exec bash "${HPCQ_CODE:?}/hpc_next/95_encdesign_part.sbatch"
