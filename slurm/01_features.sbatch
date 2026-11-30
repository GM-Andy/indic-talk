#!/bin/bash
# Frozen MultiVSR and MMS-300M features for training and every test condition.
# Run from the repo root: sbatch slurm/01_features.sbatch
#SBATCH --job-name=as_feats
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=40G
#SBATCH --time=05:00:00
source slurm/env.sh
$PY -u scripts/extract_features.py --mode train_a
$PY -u scripts/extract_features.py --mode vb2_b1 --conds v_null,v_fps8,v_crf34,v_occ75
$PY -u scripts/extract_features.py --mode zeroshot_6lang --conds v_null,v_fps8,v_occ75
$PY -u scripts/extract_features.py --mode bilingual_b1 --conds v_null
