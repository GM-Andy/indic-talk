#!/bin/bash
# Swarm decision judge, S1 and window decomposition on StableSyncNet embeddings (r076, r100, r132), CPU.
#SBATCH --job-name=easj_s1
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
EMB=${EMB:-$WORK/backlog_emb/stable}
echo "r076 $(ls $EMB | grep -c r076) r100 $(ls $EMB | grep -c r100) r132 $(ls $EMB | grep -c r132)"
python easj.py --emb "$EMB" --sample sample_used.csv --lipspeed lipspeed.csv --out "$RESULTS" --cos 1 --null both \
  --seq_rej 1 --tag stable_sr1_ --boot ${BOOT:-2000}
for V in r076 r132; do
  python easj.py --emb "$EMB" --sample sample_used.csv --lipspeed lipspeed.csv --out "$RESULTS" --cos 1 --null both \
    --seq_rej 1 --tag stable_sr1_ --ver $V --thresholds "$RESULTS/summary_stable_sr1_r100_both_en.json" --boot ${BOOT:-2000}
done
for V in r100 r076 r132; do
  python window_decomp.py --emb "$EMB" --sample sample_used.csv --lipspeed lipspeed.csv --out "$RESULTS/decomp_stable" --cos 1 --ver $V
done
echo done
