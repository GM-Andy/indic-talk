#!/bin/bash
# PREREG_SELECTIVE Part B evaluation of one SyncNet checkpoint (RUN = stock or a final.pt, NAME = label).
# Design dev clips only (hpc_next/results_hpc/design_manifest_dev.csv). Conditions:
#   clean (r100), v_fps8, v_crf40, v_occ75 (mouth occlusion, never trained), v_occfh50 (forehead control):
#     TalkVid from $WORK/versions, MultiTalk from design_versions_v2, VB2 from design_versions; degraded copies
#     in $WORK/eda_versions_{tv,mt,vb2} (eda-mat-* tasks, 29_materialise).
#   r050, r062 and the processing-matched r099 (RIFE + atempo ladders): TalkVid only (versions_ladder2, versions_ladder).
# calib = md5("cal:" + dataset:speaker) even, the same rule as 71_xwc.sbatch.
#SBATCH --job-name=eda_eval
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%x-%j.log
set -euo pipefail
CODE=${HPCQ_CODE:-$(cd "$(dirname "$0")/.." && pwd)}
export WORK=${WORK:-/scratch/$USER/indicsync_v2}
VENV=${VENV:-$WORK/envs/indicsync2}; SN=${SYNCNET_DIR:-$WORK/software/syncnet_python}
RESULTS=${RESULTS:-${HPCQ_OUT:-$CODE/research/fix/results_eda}}
export PATH=$WORK/bin:$PATH MPLCONFIGDIR=$WORK/cache/mpl XDG_CACHE_HOME=$WORK/cache
source "$VENV/bin/activate"
cd "$CODE"
mkdir -p "$RESULTS" "$WORK/eda_eval"
IDX=$WORK/eda_eval/index_${NAME:?}.csv
python - "$WORK" "$IDX" <<'PY'
import hashlib, os, sys
import pandas as pd
W, out = sys.argv[1], sys.argv[2]
d = pd.read_csv("hpc_next/results_hpc/design_manifest_dev.csv", dtype=str)
assert set(d.split) == {"dev"}
src = {"talkvid": f"{W}/versions", "multitalk": f"{W}/design_versions_v2", "voxblink2": f"{W}/design_versions"}
deg = {"talkvid": f"{W}/eda_versions_tv", "multitalk": f"{W}/eda_versions_mt", "voxblink2": f"{W}/eda_versions_vb2"}
rows = []
for r in d.itertuples():
    spk = f"{r.dataset}:{r.speaker_id}"
    cal = int(int(hashlib.md5(("cal:" + spk).encode()).hexdigest(), 16) % 2 == 0)
    base = dict(uid=r.uid, lang=r.lang, speaker=spk, calib=cal, dataset=r.dataset)
    cands = [("clean", f"{src[r.dataset]}/{r.uid}/r100")]
    cands += [(c, f"{deg[r.dataset]}/{r.uid}/{c}") for c in ("v_fps8", "v_crf40", "v_occ75", "v_occfh50")]
    if r.dataset == "talkvid":
        cands += [("r050", f"{W}/versions_ladder2/{r.uid}/r050"), ("r062", f"{W}/versions_ladder2/{r.uid}/r062"),
                  ("r099", f"{W}/versions_ladder/{r.uid}/r099")]
    for c, p in cands:
        if os.path.exists(p + ".mp4") and os.path.exists(p + ".wav"):
            rows.append(dict(base, cond=c, video=p, audio=p))
I = pd.DataFrame(rows)
I.to_csv(out, index=False)
print(I.groupby(["dataset", "cond"]).size().unstack(fill_value=0))
PY
python research/fix/eda_eval.py --index "$IDX" --runs "${RUN:?}" --names "${NAME:?}" --syncnet_dir "$SN" \
  --out "$WORK/eda_eval/$NAME" 2>&1 | grep -v -i warning
cp "$WORK/eda_eval/$NAME"/* "$RESULTS/"
