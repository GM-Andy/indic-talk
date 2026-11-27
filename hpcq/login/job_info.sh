#!/bin/bash
# Read-only: show details of this account's jobs (command, workdir, logs) and how their scripts
# checkpoint or handle signals, to plan a safe requeue. Usage: job_info.sh <jobid> [jobid ...]
set -u
for j in "$@"; do
  echo "################ job $j"
  scontrol show job "$j" 2>&1 | grep -E "JobName|UserId|JobState|RunTime|TimeLimit|Requeue|Restarts|Partition|TRES|Command|WorkDir|StdOut|StdErr|Signal" | sed 's/^ *//'
  cmd=$(scontrol show job "$j" 2>/dev/null | sed -n 's/^ *Command=//p')
  wd=$(scontrol show job "$j" 2>/dev/null | sed -n 's/^ *WorkDir=//p')
  scontrol write batch_script "$j" /tmp/hpcq_job_$j.sh >/dev/null 2>&1 && { echo "--- batch script"; cat /tmp/hpcq_job_$j.sh; rm -f /tmp/hpcq_job_$j.sh; }
  echo "--- checkpoint / signal hints in $wd"
  grep -rnIiE "checkpoint|ckpt|resume|SIGUSR|SIGTERM|signal\.|--signal|requeue|save_every|save_steps" "$wd" --include=*.py --include=*.sh --include=*.sbatch --include=*.yaml 2>/dev/null | grep -v "/\.venv/\|site-packages\|/\.git/" | head -40
  out=$(scontrol show job "$j" 2>/dev/null | sed -n 's/^ *StdOut=//p'); echo "--- log tail $out"; tail -n 25 "$out" 2>&1
  echo "--- recent checkpoint-like files"
  find "$wd" -maxdepth 4 \( -name '*.pt' -o -name '*.ckpt' -o -name '*.safetensors' -o -name 'checkpoint*' \) -mmin -120 2>/dev/null | head -10 | while read f; do ls -la "$f"; done
done
