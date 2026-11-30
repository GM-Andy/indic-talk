#!/bin/bash
# The single held-out evaluation. CPU only; 1,000 speaker-bootstrap resamples.
#SBATCH --job-name=as_heldout
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=32
#SBATCH --mem=60G
#SBATCH --time=05:00:00
source slurm/env.sh
$PY -u scripts/evaluate.py --phase holdout --flagship ArticSync-ACV-Lite --n_boot 1000 --workers 16 \
    --datasets vb2_b1 --out results/heldout
$PY -u scripts/evaluate.py --phase holdout --flagship ArticSync-ACV-Lite --n_boot 1000 --workers 16 \
    --datasets zeroshot_6lang --skip_extras --out results/heldout
