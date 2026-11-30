#!/bin/bash
# bm-attr's insightface root is software/LatentSync/checkpoints/auxiliary. Show it and make models/buffalo_l available there.
W=/scratch/tanmay.mohan.ug24/indicsync_v2; R=$W/software/LatentSync/checkpoints/auxiliary
S=$W/cache/insightface/models/buffalo_l
ls -la $R | head -20; ls -la $R/models 2>&1 | head -10
if [ -L $R/models ] && [ ! -e $R/models ]; then echo "dangling models symlink -> $(readlink $R/models)"; fi
if [ ! -e $R/models/buffalo_l ]; then
  [ -d $R/models ] || { [ -e $R/models ] && echo "models exists but is not a dir" || mkdir -p $R/models; }
  [ -d $R/models ] && ln -sfn $S $R/models/buffalo_l && echo "linked $R/models/buffalo_l -> $S"
fi
ls -la $R/models/buffalo_l/ 2>&1 | head -8
grep -n "insightface\|FaceAnalysis\|root=" $W/software/LatentSync/*/*.py 2>/dev/null | grep -i "root\|FaceAnalysis" | head -5
