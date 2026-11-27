#!/bin/bash
# Export files from a working copy so hpcq can bring them back to git.
# Code files get a .txt suffix (hpcq only returns data/text extensions). CSVs over 4 MB are split
# into parts of about 4 MB that each repeat the header (<name>.partNN.csv). Media is never copied.
# Usage: export_files.sbatch <repo dir> <path> [path ...]   (paths relative to repo; dirs recurse)
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:30:00
set -u
repo=${1:?repo}; shift
out=${HPCQ_OUT:-.}/export; mkdir -p "$out"
cd "$repo"
find "$@" -type f \( -name '*.csv' -o -name '*.md' -o -name '*.json' -o -name '*.txt' -o -name '*.py' \
   -o -name '*.sbatch' -o -name '*.sh' -o -name '*.png' -o -name '*.tsv' -o -name '*.yaml' -o -name '*.log' \) \
   -not -path '*/results_smoke/*' | sort > "$out/MANIFEST.txt"
while read -r f; do
  mkdir -p "$out/$(dirname "$f")"
  size=$(stat -c %s "$f")
  case "$f" in
    *.py|*.sh|*.sbatch) cp "$f" "$out/$f.txt" ;;
    *.csv) if [ "$size" -gt 4000000 ]; then
             head -1 "$f" > "$out/.hdr"
             tail -n +2 "$f" | split -C 3900000 -d -a 2 - "$out/$f.part"
             for p in "$out/$f".part??; do cat "$out/.hdr" "$p" > "$p.csv"; rm "$p"; done
           else cp "$f" "$out/$f"; fi ;;
    *) [ "$size" -lt 4000000 ] && cp "$f" "$out/$f" ;;
  esac
  echo "$size $(md5sum "$f" | cut -c1-12) $f"
done < "$out/MANIFEST.txt" > "$out/SIZES.txt"
rm -f "$out/.hdr"
cat "$out/SIZES.txt"; du -sh "$out"
