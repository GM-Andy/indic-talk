#!/bin/bash
# Stage the insightface buffalo_l model where insightface looks (compute nodes have no internet).
W=/scratch/tanmay.mohan.ug24/indicsync_v2
U=https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip
for R in "$HOME/.insightface" "$W/cache/insightface"; do
  d=$R/models/buffalo_l; mkdir -p "$d"
  if [ "$(ls "$d"/*.onnx 2>/dev/null | wc -l)" -ge 5 ]; then echo "$d already has onnx files"; continue; fi
  curl -fsSL --retry 3 -m 600 -o /tmp/buffalo_l.$$.zip "$U" && python3 -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" /tmp/buffalo_l.$$.zip "$d" && rm -f /tmp/buffalo_l.$$.zip
  ls -la "$d" | head -12
done
echo "HOME=$HOME"; df -h "$HOME" 2>/dev/null | tail -1
