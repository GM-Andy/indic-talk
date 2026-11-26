#!/bin/bash
# Back up a working copy's uncommitted code and small results so they reach git.
# Copies text/figure files (no media, weights or arrays) from the given dirs into
# $HPCQ_OUT/backup (harvested by hpcq) and writes a tar of the same files to $HOME/backups.
# Also saves git status/diff/log of the working copy and tails of the given log dir.
# Usage: backup_results.sbatch <repo dir> <log dir> <subdir> [subdir ...]   (subdirs relative to repo)
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:30:00
set -u
repo=${1:?repo}; logs=${2:?log dir}; shift 2
out=${HPCQ_OUT:-.}/backup; mkdir -p "$out/git" "$out/logs"
git -C "$repo" status --short > "$out/git/status.txt" 2>&1
git -C "$repo" log --oneline -15 > "$out/git/log.txt" 2>&1
git -C "$repo" diff > "$out/git/diff.txt" 2>&1
git -C "$repo" rev-parse --abbrev-ref HEAD >> "$out/git/log.txt" 2>&1
list=$(mktemp)
for s in "$@"; do
  (cd "$repo" && find "$s" -type f -size -5M \( -name '*.csv' -o -name '*.md' -o -name '*.json' -o -name '*.py' \
     -o -name '*.sbatch' -o -name '*.sh' -o -name '*.txt' -o -name '*.png' -o -name '*.tsv' -o -name '*.yaml' \)) >> "$list"
done
(cd "$repo" && rsync -a --files-from="$list" . "$out/files/") || (cd "$repo" && tar cf - -T "$list" | tar xf - -C "$out/files")
mkdir -p "$HOME/backups"
tar czf "$HOME/backups/indic-talk-results-$(date +%Y%m%d-%H%M).tgz" -C "$repo" -T "$list" && echo "home tar ok: $(ls -t $HOME/backups | head -1)"
for f in "$logs"/*.log; do tail -n 60 "$f" > "$out/logs/$(basename "$f")"; done 2>/dev/null
echo "files: $(wc -l < "$list"), bytes: $(du -sh "$out" | cut -f1)"
wc -l "$list"; cat "$out/git/status.txt" | head -50
