#!/bin/bash
# lipaudit: kind=login
#SBATCH --time=00:15:00
# Read-only survey of the cluster, so Claude can fill in partitions, gres names, limits and quotas.
# Prints no secrets: no env dump, no token files.
set -u
OUT=@RUN@; mkdir -p "$OUT"
{
  echo "== host"; hostname; uname -a; date -u
  echo "== slurm partitions (partition, gres, timelimit, nodes, cpus, mem)"; sinfo -o "%P %G %l %D %c %m" 2>&1
  echo "== nodes and gres"; sinfo -N -o "%N %P %G %T %c %m" 2>&1 | head -40
  echo "== gres types"; scontrol show node 2>/dev/null | grep -Eo "Gres=[^ ]+" | sort | uniq -c
  echo "== qos / limits"; sacctmgr -n show qos format=Name,MaxWall,MaxTRESPU,MaxJobsPU 2>&1 | head -20
  echo "== my associations"; sacctmgr -n show assoc user="$(id -un)" format=Account,Partition,QOS,MaxWall 2>&1 | head -20
  echo "== scrontab available?"; command -v scrontab && scrontab -l 2>&1 | head -3
  echo "== storage"; df -h "$HOME" /scratch /scratch/"$(id -un)" 2>/dev/null; quota -s 2>/dev/null | head -10
  echo "== software"; command -v python3 && python3 --version; command -v conda; command -v uv; command -v ffmpeg
  command -v git && git --version; command -v module && module avail 2>&1 | head -60
  echo "== internet from login node"
  for u in https://huggingface.co https://github.com https://pypi.org/simple/ https://download.pytorch.org/whl/ https://www.youtube.com; do
    printf "%s " "$u"; curl -s -o /dev/null -m 10 -w "%{http_code}\n" "$u" || echo fail
  done
  echo "== containers"; command -v apptainer singularity docker podman 2>/dev/null
} > "$OUT/env_check.txt" 2>&1
echo "wrote $OUT/env_check.txt"
