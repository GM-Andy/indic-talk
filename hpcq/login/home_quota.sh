#!/bin/bash
# Report HOME quota and biggest HOME dirs; point ~/.insightface at the scratch copy (a symlink needs no quota).
echo "HOME=$HOME"; (lfs quota -h -u $USER /home 2>/dev/null || quota -s 2>/dev/null || true) | head -12
du -xsh $HOME/.[a-zA-Z]* $HOME/* 2>/dev/null | sort -rh | head -12
S=/scratch/tanmay.mohan.ug24/indicsync_v2/cache/insightface
if [ -d $S/models/buffalo_l ] && [ "$(ls $S/models/buffalo_l/*.onnx | wc -l)" -ge 5 ]; then
  rm -rf $HOME/.insightface/models/buffalo_l 2>/dev/null
  mkdir -p $HOME/.insightface/models 2>&1 | head -2
  ln -sfn $S/models/buffalo_l $HOME/.insightface/models/buffalo_l && echo "linked ~/.insightface/models/buffalo_l -> $S/models/buffalo_l"
  ls -la $HOME/.insightface/models/ | head
fi
echo "scratch quota:"; (lfs quota -h -u $USER /scratch 2>/dev/null || df -h /scratch/tanmay.mohan.ug24 | tail -1) | head -8
