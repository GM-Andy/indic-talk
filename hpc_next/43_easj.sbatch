#!/bin/bash
# Evidence-aware sequential judge (research/swarm/decision_judge/PREREG_EASJ.md) on saved embeddings, CPU.
# JUDGE=stable: StableSyncNet per-frame embeddings from bk-embed ($WORK/backlog_emb/stable, 1 - cosine).
#SBATCH --job-name=easj
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%x-%j.log
set -uo pipefail
CODE=${HPCQ_CODE:-$(cd "$(dirname "$0")/.." && pwd)}
export WORK=${WORK:-/scratch/$USER/indicsync_v2}
VENV=${VENV:-$WORK/envs/indicsync2}
RESULTS=${RESULTS:-${HPCQ_OUT:-$CODE/research/swarm/decision_judge/results}}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} MPLCONFIGDIR=$WORK/cache/mpl
mkdir -p "$RESULTS"; source "$VENV/bin/activate"; cd "$CODE/research/swarm/decision_judge"
JUDGE=${JUDGE:-stable}
EMB=${EMB:-$WORK/backlog_emb/$JUDGE}
COS=0; [ "$JUDGE" = stable ] && COS=1
ls "$EMB" | head -3; echo "npz files: $(ls "$EMB" | grep -c npz)"
for NULL in $(echo ${NULLS:-both shift} | tr , ' '); do
  for CL in ${CALIBS:-en}; do
    for SR in 1 0; do
      python easj.py --emb "$EMB" --sample sample_used.csv --lipspeed lipspeed.csv --out "$RESULTS" \
        --cos $COS --null "$NULL" --calib_langs "$CL" --seq_rej $SR --tag "${JUDGE}_sr${SR}_" --boot ${BOOT:-2000}
    done
  done
done
echo done
