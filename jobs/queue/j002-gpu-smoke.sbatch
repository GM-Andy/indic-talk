#!/bin/bash
# lipaudit: kind=rtx
# lipaudit: after=j001-setup-env
#SBATCH --job-name=lipaudit-smoke
#SBATCH --partition=@GPU_PARTITION@
#SBATCH --gres=@RTX_GRES@
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
# GPU sanity check and throughput probe: 10 clips through face crop + SyncNet.
set -euo pipefail
source @ENV@
OUT=@RUN@; mkdir -p "$OUT"
nvidia-smi > "$OUT/nvidia_smi.txt"
python -c "import torch; print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))" | tee "$OUT/torch_cuda.txt"
head -11 @WORK@/data/talkvid_bench.csv > "$OUT/smoke.csv"
start=$(date +%s)
python scripts/embed_clips.py --manifest "$OUT/smoke.csv" --out "$OUT" --weights @WORK@/weights --det-scale 0.5
echo "10 clips in $(( $(date +%s) - start )) s" | tee "$OUT/throughput.txt"
