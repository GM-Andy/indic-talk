#!/bin/bash
# hpcq smoke job: proves the queue loop works and records the job environment.
# CPU only, under a minute. Writes $HPCQ_OUT/env.md.
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:05:00
set -u
out=${HPCQ_OUT:-.}/env.md
{
  echo "# hpcq hello"
  echo "- date: $(date -u +%FT%TZ)"
  echo "- user: $USER, host: $(hostname), slurm job: ${SLURM_JOB_ID:-none}, partition: ${SLURM_JOB_PARTITION:-?}"
  echo "- cwd: $PWD"
  echo "- REPO_DIR: ${REPO_DIR:-unset}, HPCQ_CODE: ${HPCQ_CODE:-unset}"
  echo "- python3: $(python3 --version 2>&1), conda: $(command -v conda || echo none)"
  echo "- miniconda: $(ls -d $HOME/miniconda3 2>/dev/null || echo none)"
  echo "- internet from compute node: $(curl -sI -m 10 https://huggingface.co -o /dev/null -w '%{http_code}' 2>/dev/null || echo no)"
  echo "- WORK=${WORK:-unset}: $(ls -d "${WORK:-/nonexistent}" 2>/dev/null && du -sh "$WORK" 2>/dev/null | cut -f1)"
  echo
  echo "## WORK contents (top level)"
  ls -la "${WORK:-/nonexistent}" 2>&1 | head -40
  echo
  echo "## scratch dirs"
  ls -d /scratch/*/indicsync* 2>&1 | head -20
  echo
  echo "## quota"
  df -h "$HOME" "/scratch/$USER" 2>&1
} > "$out"
cat "$out"
