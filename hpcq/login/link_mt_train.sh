#!/bin/bash
# Symlink Rohan's mt_train (MultiTalk fine-tune clips, tracks, lists) into this account's WORK, read-only use.
# Prints counts of clips, tracks and list lines per language.
set -u
SRC=/scratch/rohan.gupta.ug24/indicsync_v2/mt_train; DST=/scratch/tanmay.mohan.ug24/indicsync_v2/mt_train
if [ ! -e "$DST" ]; then ln -s "$SRC" "$DST" && echo "linked $DST -> $SRC"; else echo "exists: $(ls -ld $DST)"; fi
for l in train_en train_ja val_en val_ja; do echo "$l.txt lines: $(wc -l < $DST/lists/$l.txt 2>/dev/null)"; done
echo "clips: $(ls $DST/clips | wc -l) (en $(ls $DST/clips | grep -c '_en_\|^en') ja $(ls $DST/clips | grep -c '_ja_\|^ja'))"
echo "tracks: $(ls $DST/tracks | wc -l)"
head -3 $DST/lists/train_en.txt | cut -c1-160
for l in en ja; do echo "$l speakers in train list: $(sed 's#.*/##' $DST/lists/train_$l.txt | sed -E 's/_[0-9]+(_[0-9]+)?(\.[a-z0-9]+)?$//' | sort -u | wc -l)"; done
