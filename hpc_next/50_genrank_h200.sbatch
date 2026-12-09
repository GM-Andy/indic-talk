#!/bin/bash
# Generator-ranking experiment on one H200 (needed for MuseTalk's torch 2.0.1 cu118 build). Same env as 50_genrank.sbatch.
#SBATCH --job-name=genrank_h200
#SBATCH --account=h200_general
#SBATCH --qos=h200_general_qos
#SBATCH --partition=h200
#SBATCH --gres=gpu:nvidia_h200_nvl:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=12:00:00
exec bash "${HPCQ_CODE:?}/hpc_next/50_genrank.sbatch"
