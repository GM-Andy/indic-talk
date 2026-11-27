#!/bin/bash
#SBATCH --job-name=indicsync_sydiag
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/%u/logs/slurm-%x-%j.log
export PATH="${FFMPEG_BIN:-/scratch/tanmay.mohan.ug24/indicsync_v2/bin}:$PATH"   # static ffmpeg lives here; compute nodes have none
source /scratch/$USER/hpcenv.sh
source /scratch/$USER/venvs/indicsync2/bin/activate
export SY_DIR=$WORK/software/Synchformer SY_CKPT=23-12-23T18-33-57
nvidia-smi -L; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python $REPO_DIR/12_synch_diag.py --n ${N:-6}
