#!/bin/bash
# CCA baseline, then every frozen-encoder arm in scripts/train.py ARMS, 3 seeds each, then dev metrics.
# ArticSync-ACV-Lite takes about 4 minutes per seed on one RTX 6000.
#SBATCH --job-name=as_train
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=40G
#SBATCH --time=04:00:00
source slurm/env.sh
$PY -u scripts/fit_cca.py
$PY -u scripts/train.py --arms frozen --steps 2800 --bs 64 --lr 6e-4
$PY -u scripts/train.py --arms ft --steps 2400 --bs 32 --lr 6e-4 --lr_lora 1.5e-4   # LoRA ablation
$PY -u scripts/evaluate.py --phase dev
