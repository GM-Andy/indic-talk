#!/bin/bash
# Login node: get the LRS3 test set onto scratch for the published sync protocols (research/PREREG_PHASESYNC.md).
# STEP=probe (default): list Synchformer/VocaLiST LRS3 split files in our software tree; test HF reachability.
# STEP=fetch: stream the public mirror Darknsu/lrs3_all_video_wav video tarball (21.7 GB) (official 224x224 face crops,
#   flattened names <ytid>_<clip>.mp4), keeping only clips whose <ytid> is in the LRS3 test list (TESTLIST, one
#   "test/<ytid>/<clip>" or "<ytid>/<clip>" per line). Also fetches mattymchen/lrs3-test (1,321 mouth ROIs + labels)
#   as a cross-check of the clip count.
set -uo pipefail
WORK=${WORK:-/scratch/$USER/indicsync_v2}
D=$WORK/lrs3; mkdir -p "$D"
STEP=${STEP:-probe}
HF=https://huggingface.co/datasets
if [ "$STEP" = probe ]; then
  echo "== LRS3-related files in software/"
  find "$WORK/software" -maxdepth 6 \( -iname '*lrs3*' -o -iname '*lrs*test*' \) 2>/dev/null | head -40
  for f in $(find "$WORK/software" -maxdepth 6 -type f \( -iname '*lrs3*test*' -o -iname '*lrs3*.txt' -o -iname '*lrs3*.csv' -o -iname '*lrs3*.tsv' \) 2>/dev/null | head -8); do
    echo "-- $f ($(wc -l < "$f") lines)"; head -3 "$f"
  done
  echo "== Synchformer configs mentioning lrs3"
  grep -ril "lrs3" "$WORK/software" --include=*.yaml --include=*.py 2>/dev/null | head -15
  echo "== HF reachability"
  curl -s -o /dev/null -w "api %{http_code}\n" "https://huggingface.co/api/datasets/mattymchen/lrs3-test"
  curl -sL -r 0-1000 -o /dev/null -w "range %{http_code} %{speed_download}\n" "$HF/Darknsu/lrs3_all_video_wav/resolve/main/video.tar.gz"
  df -h "$WORK" | tail -1
  exit 0
fi
if [ "$STEP" = sfcheck ]; then
  # Can the face-crop dump serve Synchformer's LRS3 protocol (its own pretrain hold-out, data/lrs3_test.txt)?
  SF=$WORK/software/Synchformer/data
  head -4 "$SF/fixed_offsets_lrs3/test_size21_crop5_min-2.00_max2.00.csv"; wc -l "$SF/fixed_offsets_lrs3/test_size21_crop5_min-2.00_max2.00.csv"
  find "$SF/lrs3" | head -8; ls "$SF" | head -30
  n=0; hit=0; seg=0
  while read -r id; do
    n=$((n+1)); f=$(echo "$id" | sed -E 's#^pretrain/##; s#/#_#')
    [ -f "$D/all/video/$f.mp4" ] && hit=$((hit+1))
    ls "$D/all/video/${f}_"*.mp4 >/dev/null 2>&1 && seg=$((seg+1))
    [ $n -ge 300 ] && break
  done < "$SF/lrs3_test.txt"
  echo "first $n Synchformer test ids: whole clip present $hit, segmented present $seg"
  f=$(head -1 "$SF/lrs3_test.txt" | sed -E 's#^pretrain/##; s#/#_#')
  ls -la "$D/all/video/$f"* | head
  FP=$WORK/bin/ffprobe; [ -x "$FP" ] || FP=ffprobe
  for x in $(ls "$D/all/video/$f"* | head -3); do $FP -v error -show_entries stream=width,height,r_frame_rate,duration -of csv=p=0 "$x"; done
  exit 0
fi
if [ "$STEP" = fetchall ]; then
  # No public LRS3 test id list: take every clip (21.7 GB), then identify the 1,321 test clips by matching audio
  # against mattymchen/lrs3-test (scripts/lrs3_match.py, CPU task).
  mkdir -p "$D/all"
  if [ ! -f "$D/all/.done" ]; then
    curl -sL --retry 5 "$HF/Darknsu/lrs3_all_video_wav/resolve/main/video.tar.gz" | tar -xz -C "$D/all" && touch "$D/all/.done"
  fi
  echo "clips: $(ls "$D/all/video" | wc -l)"
  for p in train-00000-of-00002-6d235766a16b101a train-00001-of-00002-a89b175a3b0aa629; do
    [ -f "$D/roi_$p.parquet" ] || curl -sL --retry 5 -o "$D/roi_$p.parquet" "$HF/mattymchen/lrs3-test/resolve/main/data/$p.parquet"
  done
  command -v uv >/dev/null || export PATH=$WORK/bin:$HOME/.local/bin:$PATH
  export UV_CACHE_DIR=$WORK/cache/uv UV_HTTP_TIMEOUT=600
  "$WORK/envs/indicsync2/bin/python" -c "import pyarrow" 2>/dev/null || uv pip install -q --python "$WORK/envs/indicsync2/bin/python" pyarrow
  "$WORK/envs/indicsync2/bin/python" -c "import pyarrow; print('pyarrow', pyarrow.__version__)"
  ls -la "$D" | head; du -sh "$D"; exit 0
fi
if [ "$STEP" = tokfind ]; then   # paths only, never contents
  ls -la "$WORK/cache/huggingface/" 2>&1 | head; ls -la "$HOME/.cache/huggingface/" 2>&1 | head
  find /scratch/$USER "$HOME" -maxdepth 6 \( -name token -o -name '*hf*token*' -o -name '.hf_token' \) -type f 2>/dev/null | head -20
  exit 0
fi
if [ "$STEP" = tokcheck ]; then
  TF=$WORK/cache/huggingface/token; [ -s "$TF" ] && echo "token file present" || echo "no token file"
  [ -s "$TF" ] || exit 0
  HDR=$(mktemp "$WORK/cache/.hfhdr.XXXXXX"); chmod 600 "$HDR"; trap 'rm -f "$HDR"' EXIT
  printf 'Authorization: Bearer %s\n' "$(tr -d '[:space:]' < "$TF")" > "$HDR"
  curl -s -o /dev/null -w "gated api %{http_code}\n" -H @"$HDR" https://huggingface.co/api/datasets/TheNHz/ellipsis-lrs3-raw/tree/main/verification
  curl -sL -r 0-1023 -o /dev/null -w "tar range %{http_code}\n" -H @"$HDR" https://huggingface.co/datasets/TheNHz/ellipsis-lrs3-raw/resolve/main/ainncy/pretrain.00.tar
  exit 0
fi
if [ "$STEP" = sffetch ]; then
  # Full-face LRS3 pretrain clips for Synchformer's own test list (data/lrs3_test.txt, 5,966 clips) from the gated
  # mirror TheNHz/ellipsis-lrs3-raw (uncompressed tars pretrain.00..NN, ~1.3 GB each). The mirror holds 89% of
  # pretrain; 3,821 of the 5,966 test clips are present (checked 3 Dec against verification/pretrain_mp4.lst).
  # Token: read from $WORK/cache/huggingface/token (placed by Tanmay; never printed or committed).
  # TARS=00,01,... picks the tars for this job (each job stays under the login time cap).
  : "${TARS:?set TARS}"
  TF=$WORK/cache/huggingface/token; [ -s "$TF" ] || { echo "no token at \$WORK/cache/huggingface/token"; exit 3; }
  HDR=$(mktemp "$WORK/cache/.hfhdr.XXXXXX"); chmod 600 "$HDR"; trap 'rm -f "$HDR"' EXIT
  printf 'Authorization: Bearer %s\n' "$(tr -d '[:space:]' < "$TF")" > "$HDR"   # header from a file: not visible in ps
  SFL=$WORK/software/Synchformer/data/lrs3_test.txt
  mkdir -p "$D/sf"; sed -E 's#\r##; s#$#.*#' "$SFL" > "$D/sf/patterns.txt"
  R=https://huggingface.co/datasets/TheNHz/ellipsis-lrs3-raw/resolve/main/ainncy
  for i in ${TARS//,/ }; do   # TARS=00,01,... (commas: queue env values cannot hold spaces)
    [ -f "$D/sf/.done_$i" ] && { echo "tar $i done"; continue; }
    curl -sL --retry 5 -H @"$HDR" "$R/pretrain.$i.tar" \
      | tar -x -C "$D/sf" --wildcards -T "$D/sf/patterns.txt" 2>>"$D/sf/tar_$i.err"
    rc=("${PIPESTATUS[@]}")   # tar fails on every pattern absent from this tar; trust curl's exit status
    [ "${rc[0]}" = 0 ] && touch "$D/sf/.done_$i"
    echo "tar $i: curl ${rc[0]} clips so far $(find "$D/sf/pretrain" -name '*.mp4' 2>/dev/null | wc -l)"
  done
  du -sh "$D/sf"; ls "$D/sf"/.done_* | wc -l; exit 0
fi
if [ "$STEP" = fetch ]; then
  TL=${TESTLIST:?set TESTLIST to the LRS3 test list path}
  sed -E 's#^(test/)?##; s#/#_#; s#\.mp4$##' "$TL" | sort -u > "$D/test_ids.txt"
  sed -E 's/_[0-9]{5}$//' "$D/test_ids.txt" | sort -u > "$D/test_ytids.txt"   # YouTube ids may contain _
  echo "test clips $(wc -l < "$D/test_ids.txt"), videos $(wc -l < "$D/test_ytids.txt")"
  for kind in video; do   # official LRS3 mp4s carry their audio; the 41 GB wav tarball is not needed
    mkdir -p "$D/$kind"
    awk -v k="$kind" '{print k "/" $1 "_*"}' "$D/test_ytids.txt" > "$D/patterns_$kind.txt"
    curl -sL --retry 5 "$HF/Darknsu/lrs3_all_video_wav/resolve/main/$kind.tar.gz" \
      | tar -xz -C "$D" --wildcards -T "$D/patterns_$kind.txt" 2>"$D/tar_$kind.err"
    echo "$kind: $(ls "$D/$kind" | wc -l) files"
  done
  for p in train-00000-of-00002-6d235766a16b101a train-00001-of-00002-a89b175a3b0aa629; do
    [ -f "$D/roi_$p.parquet" ] || curl -sL --retry 5 -o "$D/roi_$p.parquet" "$HF/mattymchen/lrs3-test/resolve/main/data/$p.parquet"
  done
  ls -la "$D" | head; du -sh "$D"
fi
