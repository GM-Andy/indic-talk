#!/bin/bash
# Data check: same as 45_audit_h200.sbatch (cut, then the exp 3 audit table) on one rtx GPU slice,
# faculty account, for when the H200 node is reserved. Same env; use NPAR 2 and NPROC 6.
#SBATCH --job-name=audit_slice
#SBATCH --account=tapas.pandit
#SBATCH --qos=faculty
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=24:00:00
exec bash "${HPCQ_CODE:?}/hpc_next/45_audit_h200.sbatch"
