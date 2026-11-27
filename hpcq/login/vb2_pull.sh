#!/bin/bash
# Login node: pull the private Kaggle dataset iztanmaymohan/indicsync-voxblink2-clips (VoxBlink2,
# one tar per language plus sample/status CSVs) into $WORK/vb2 and unpack each tar into
# $WORK/vb2/clips_<lang>/. Uses the Kaggle CLI venv that kaggle_export.sh builds. Re-run to pick up
# new dataset versions; tars already unpacked (same size) are skipped. Never prints the token.
# Only file counts and the CSVs go to HPCQ_OUT.
set -uo pipefail
WORK=${WORK:-/scratch/tanmay.mohan.ug24/indicsync_v2}
DS=${DS:-iztanmaymohan/indicsync-voxblink2-clips}
D=$WORK/vb2; mkdir -p "$D/dl"
export KAGGLE_CONFIG_DIR=${KAGGLE_CONFIG_DIR:-/scratch/tanmay.mohan.ug24/.kaggle}
[ -s "$KAGGLE_CONFIG_DIR/access_token" ] && export KAGGLE_API_TOKEN="$(tr -d ' \n\r' < "$KAGGLE_CONFIG_DIR/access_token")"
KV=$WORK/envs/kaggle_cli
[ -x "$KV/bin/kaggle" ] || { echo "no Kaggle CLI venv at $KV (run kaggle_export.sh once)" >&2; exit 4; }
"$KV/bin/kaggle" datasets files "$DS" 2>&1 | head -20
"$KV/bin/kaggle" datasets download "$DS" -p "$D/dl" --unzip -q || { echo "download failed" >&2; exit 5; }
ls -la "$D/dl"
for t in "$D"/dl/*.tar; do
  [ -e "$t" ] || continue
  l=$(basename "$t" .tar); l=${l#vb2_clips_}; dst=$D/clips_$l; stamp=$dst/.from_$(stat -c %s "$t")
  [ -e "$stamp" ] && { echo "$l: already unpacked"; continue; }
  mkdir -p "$dst" && tar -xf "$t" -C "$dst" && touch "$stamp" && rm -f "$t" \
    && echo "$l: $(find "$dst" -name '*.mp4' | wc -l) mp4 unpacked"
done
for x in "$D"/dl/vb2_clips_*; do      # the CLI's --unzip may already have expanded the tar into a dir
  [ -d "$x" ] || continue; l=${x##*/vb2_clips_}; mkdir -p "$D/clips_$l"
  find "$x" -name '*.mp4' -exec mv -n -t "$D/clips_$l" {} + && rmdir "$x" 2>/dev/null
  echo "$l: $(find "$D/clips_$l" -name '*.mp4' | wc -l) mp4"
done
mkdir -p "$D/clips_flat"      # rep_judges wants one flat dir CLIPS/<uid>.mp4: symlink every language into it
find "$D"/clips_* -path "$D/clips_flat" -prune -o -name '*.mp4' -print | while read -r f; do ln -sfn "$f" "$D/clips_flat/$(basename "$f")"; done
echo "clips_flat: $(ls "$D/clips_flat" | wc -l) links" && date > "$D/clips_flat/.READY"
for c in "$D"/dl/*.csv; do [ -e "$c" ] && cp "$c" "${HPCQ_OUT:-$D}/"; done
for d in "$D"/clips_*; do [ -d "$d" ] && echo "$(basename "$d"): $(find "$d" -name '*.mp4' | wc -l) mp4, $(du -sh "$d" | cut -f1)"; done | tee "${HPCQ_OUT:-$D}/vb2_counts.txt"
exit 0
