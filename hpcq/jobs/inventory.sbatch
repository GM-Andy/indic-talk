#!/bin/bash
# hpcq inventory: what this account has for the indicsync jobs (envs, software, data,
# model caches, stray result folders). CPU only, read-only. Writes $HPCQ_OUT/inventory.md.
#SBATCH --cpus-per-task=2
#SBATCH --mem=2G
#SBATCH --time=00:20:00
set -u
out=${HPCQ_OUT:-.}/inventory.md
W=${WORK:-/scratch/$USER/indicsync_v2}
sec() { echo; echo "## $*"; }
{
echo "# inventory: $USER on $(hostname), $(date -u +%FT%TZ)"
sec "WORK=$W"
ls -la "$W" 2>&1 | head -40
for d in clips versions preprocessed; do echo "$d: $(ls "$W/$d" 2>/dev/null | wc -l) entries"; done
sec "software"
ls -la "$W/software" 2>&1 | head; ls "$W/software/Synchformer/logs/sync_models" 2>&1 | head -5
find "$W/software" "$HOME" /scratch/$USER -maxdepth 4 -type d -name 'syncnet_python*' 2>/dev/null | head
sec "python envs"
ls -d "$W"/envs/* $HOME/miniconda3 $HOME/anaconda3 /scratch/$USER/miniconda3 /scratch/$USER/*conda* 2>&1 | head
command -v conda module 2>&1; module avail 2>&1 | grep -i -E "conda|python|cuda" | head
for v in "$W"/envs/*; do
  [ -x "$v/bin/python" ] || continue
  echo "### $v: $("$v/bin/python" --version 2>&1)"
  "$v/bin/python" -m pip list 2>/dev/null | grep -i -E "^(torch|torchaudio|torchvision|faster.whisper|ctranslate2|pyopenjtalk.*|cmudict|mediapipe|protobuf|pandas|scipy|opencv.*|transformers|uroman|av|decord) " 
done
sec "model caches"
du -sh ~/.cache/huggingface /scratch/$USER/.cache/huggingface "$W"/hf* "$W"/cache* 2>/dev/null
find ~/.cache /scratch/$USER -maxdepth 5 -type d \( -name 'models--Systran*' -o -name '*whisper*' -o -name 'torch' \) 2>/dev/null | head
sec "stray results and working copies"
find "$HOME" /scratch/$USER -maxdepth 5 \( -name results_hpc -o -name hpc_next -o -name 'indic-talk*' -o -name RUNLOG.md \) 2>/dev/null | grep -v '/hpcq/runs/' | head -30
sec "csv files changed since 14 Nov (excluding hpcq runs)"
find "$HOME" /scratch/$USER -maxdepth 6 -name '*.csv' -newermt 2026-11-14 -size -50M 2>/dev/null | grep -v '/hpcq/runs/' | head -80 | while read f; do echo "$(du -k "$f" | cut -f1)K $(date -r "$f" +%F) $f"; done
sec "sbatch logs since 14 Nov"
find "$HOME" /scratch/$USER -maxdepth 6 \( -name 'slurm-*.log' -o -name 'slurm-*.out' -o -name '*.err' \) -newermt 2026-11-14 2>/dev/null | grep -v '/hpcq/runs/' | head -30
sec "slurm"
sacct -X -n -S 2026-11-14 -o JobID,JobName%30,State,Elapsed,Partition 2>&1 | tail -40
sacctmgr -n show assoc user=$USER format=account,qos%40,maxjobs,maxsubmit 2>&1 | head
sinfo -o "%P %a %l %D %G" 2>&1 | head
sec "quota"
df -h "$HOME" /scratch/$USER 2>&1; quota -s 2>&1 | head
} > "$out" 2>&1
cat "$out"
