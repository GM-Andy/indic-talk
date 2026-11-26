#!/bin/bash
# Login node: pre-fetch torch-hub models that tasks would otherwise download at run time (compute
# nodes have no internet) into the hub cache under XDG_CACHE_HOME and TORCH_HOME on scratch.
set -u
T=/scratch/tanmay.mohan.ug24/indicsync_v2/cache
for hub in "$T/xdg/torch/hub/checkpoints" "$T/torch/hub/checkpoints"; do mkdir -p "$hub"; done
get() { url=$1 name=$2
  f=$T/xdg/torch/hub/checkpoints/$name
  [ -s "$f" ] || curl -sSfL --retry 3 -o "$f.tmp" "$url" && mv -f "$f.tmp" "$f" 2>/dev/null
  ln -sfn "$f" "$T/torch/hub/checkpoints/$name"; ls -la "$f"; }
get https://dl.fbaipublicfiles.com/mms/torchaudio/ctc_alignment_mling_uroman/model.pt model.pt   # torchaudio MMS_FA
ls -la "$T/xdg/torch/hub/checkpoints" "$T/torch/hub/checkpoints"
