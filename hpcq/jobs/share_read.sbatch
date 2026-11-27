#!/bin/bash
# Grant one other HPC user read access to directories this account owns, with ACLs
# (only that user, not everyone). Parents get traverse-only (x) access.
# Usage: share_read.sbatch <grantee> <dir> [dir ...]   dirs must be under /scratch/$USER or $HOME
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:30:00
set -u
who=${1:?grantee user}; shift
id "$who" >/dev/null 2>&1 || { echo "no such user $who"; exit 2; }
command -v setfacl >/dev/null || { echo "setfacl not installed"; exit 3; }
rc=0
for d in "$@"; do
  case "$d" in /scratch/$USER|/scratch/$USER/*|$HOME|$HOME/*) ;; *) echo "refuse $d: not under own scratch or home"; rc=1; continue ;; esac
  [ -d "$d" ] || { echo "missing $d"; rc=1; continue; }
  p=$d
  while p=$(dirname "$p"); [ "$p" != "/scratch" ] && [ "$p" != "/" ] && [ "$p" != "$(dirname "$HOME")" ]; do
    setfacl -m "u:$who:x" "$p" && echo "traverse: $p" || rc=1
  done
  if setfacl -R -m "u:$who:rX" "$d" && setfacl -R -d -m "u:$who:rX" "$d"; then
    echo "read granted: $d ($(du -sh "$d" 2>/dev/null | cut -f1))"
  else
    echo "setfacl failed on $d"; rc=1
  fi
  getfacl -p "$d" 2>/dev/null | grep -v "^#" | head -12
done
exit $rc
