#!/bin/bash
# Published judges on the same pairs and conditions as ArticSync.
#SBATCH --job-name=as_base
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=40G
#SBATCH --time=08:00:00
source slurm/env.sh
for j in syncnet_both avh_base_en synchformer_as synchformer_lrs3; do
  $PY -u scripts/eval_baselines.py --dataset vb2_b1 --judge $j --conds v_null,v_fps8,v_crf34,v_occ75
  $PY -u scripts/eval_baselines.py --dataset zeroshot_6lang --judge $j --conds v_null,v_fps8,v_occ75
  $PY -u scripts/eval_baselines.py --dataset bilingual_b1 --judge $j --conds v_null
done
