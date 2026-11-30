#!/bin/bash
# Real vs LatentSync 1.6 fakes (40 + 40 per language). LatentSync needs its own environment: set PY_LS.
#SBATCH --job-name=as_lsync
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=40G
#SBATCH --time=03:00:00
source slurm/env.sh
"${PY_LS:?python of the LatentSync env}" -u scripts/generate_latentsync.py --per_lang 40
$PY -u scripts/extract_features.py --mode latentsync_b1 --conds v_null
for j in syncnet_both avh_base_en synchformer_as synchformer_lrs3; do
  $PY -u scripts/eval_baselines.py --dataset latentsync_b1 --judge $j --conds v_null --no_shifts
done
