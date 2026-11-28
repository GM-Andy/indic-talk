#!/bin/bash
#SBATCH --job-name=avh_pslite
#SBATCH --account=general
#SBATCH --qos=general
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/home/anahad.singh.ug24/indic-talk/logs/%x-%j.out
#SBATCH --error=/home/anahad.singh.ug24/indic-talk/logs/%x-%j.err
set -euo pipefail
mkdir -p /home/anahad.singh.ug24/indic-talk/logs
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
srun /scratch/anahad.singh.ug24/indicsync/env/bin/python -u \
    /home/anahad.singh.ug24/indic-talk/experiments/avhubert_phasesync/run_avhubert_phasesync.py
