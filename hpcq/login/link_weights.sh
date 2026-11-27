#!/bin/bash
# Login node: make sure Tanmay's $WORK/software has every judge weight the backlog scripts expect,
# linking from hpc5's copy (shared read-only) when missing. Read-only on hpc5's side.
set -u
T=/scratch/tanmay.mohan.ug24/indicsync_v2/software R=/scratch/rohan.gupta.ug24/indicsync_v2/software
for f in LatentSync/checkpoints/stable_syncnet.pt syncnet_python/data/syncnet_v2.model \
         syncnet_python/detectors/s3fd/weights/sfd_face.pth \
         Synchformer/logs/sync_models/23-12-23T18-33-57/23-12-23T18-33-57.pt \
         Synchformer/logs/sync_models/23-12-23T18-33-57/cfg-23-12-23T18-33-57.yaml; do
  if [ -s "$T/$f" ]; then echo "ok      $f"
  elif [ -s "$R/$f" ]; then mkdir -p "$(dirname "$T/$f")" && ln -sfn "$R/$f" "$T/$f" && echo "linked  $f"
  else echo "MISSING $f (in neither)"; find "$T" "$R" -name "$(basename "$f")" 2>/dev/null | head -3; fi
done
ls -la "$T/LatentSync/checkpoints" 2>&1 | head
