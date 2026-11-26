#!/bin/bash
# Snapshot of cluster load: pending reasons and GPU slice use. CPU only, seconds.
#SBATCH --cpus-per-task=1
#SBATCH --mem=512M
#SBATCH --time=00:05:00
squeue -o "%.8i %.10u %.20j %.8T %.10M %.9P %.25b %R" 2>&1 | head -80
echo; sinfo -N -o "%N %P %T %G %C" 2>&1
echo; scontrol show node 2>/dev/null | grep -E "NodeName|AllocTRES|CfgTRES" | head -40
