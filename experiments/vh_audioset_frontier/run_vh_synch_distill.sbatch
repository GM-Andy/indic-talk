#!/bin/bash
#SBATCH --job-name=vh_as_kd
#SBATCH --account=general
#SBATCH --qos=general
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/home/anahad.singh.ug24/indic-talk/logs/%x-%j.out
#SBATCH --error=/home/anahad.singh.ug24/indic-talk/logs/%x-%j.err
set -euo pipefail
mkdir -p /home/anahad.singh.ug24/indic-talk/logs
nvidia-smi -L
export OMP_NUM_THREADS=8
srun /scratch/tanmay.mohan.ug24/indicsync_v2/envs/indicsync2/bin/python -u \
    /home/anahad.singh.ug24/indic-talk/experiments/vh_audioset_frontier/run_vh_synch_distill.py
