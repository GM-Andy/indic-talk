#!/bin/bash
# hpc_next/99_langpilot.sbatch under the faculty association (QOS faculty: up to 8 GPUs at once), so the
# pilot's 12 training runs go side by side on rtx slices instead of one at a time under account general.
#SBATCH --account=tapas.pandit
#SBATCH --qos=faculty
CODE=${HPCQ_CODE:-$(cd "$(dirname "$0")/.." && pwd)}
exec bash "$CODE/hpc_next/99_langpilot.sbatch" "$@"
