#!/bin/bash
# lipaudit: kind=login
# lipaudit: after=j001-setup-env
#SBATCH --time=01:00:00
# Second judge setup: LatentSync at a pinned commit, its StableSyncNet checkpoint, InsightFace
# landmark models, and the extra Python packages. Login node (needs internet).
set -euo pipefail
source @ENV@
W=@WORK@; OUT=@RUN@; mkdir -p "$OUT" "$W/ext" "$W/weights/insightface"
LS_COMMIT=a229c3948406bc2cf6eaf4873e662e70c6a04746
[[ -d "$W/ext/LatentSync/.git" ]] || git clone -q https://github.com/bytedance/LatentSync "$W/ext/LatentSync"
git -C "$W/ext/LatentSync" checkout -q "$LS_COMMIT"
export PATH="$W/bin:$PATH"
uv pip install "torchvision==0.21.0" --index-url https://download.pytorch.org/whl/cu124
uv pip install "insightface==0.7.3" "onnxruntime==1.20.1" "kornia==0.8.0" "diffusers==0.32.2" \
  "librosa==0.10.2.post1" "omegaconf==2.3.0" "einops==0.8.0"
[[ -s "$W/weights/stable_syncnet.pt" ]] || curl -sSfL -o "$W/weights/stable_syncnet.pt" \
  https://huggingface.co/ByteDance/LatentSync-1.6/resolve/main/stable_syncnet.pt
sha256sum "$W/weights/stable_syncnet.pt" > "$OUT/stable_syncnet.sha256"
# InsightFace downloads buffalo_l into <root>/models on first use; trigger it here, where there is internet
python - <<'PY' | tee "$OUT/insightface_ok.txt"
from insightface.app import FaceAnalysis
app = FaceAnalysis(allowed_modules=["detection", "landmark_2d_106"], root="@WORK@/weights/insightface",
                   providers=["CPUExecutionProvider"])
app.prepare(ctx_id=-1, det_size=(512, 512))
print("insightface ready")
PY
