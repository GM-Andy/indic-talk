#!/bin/bash
# PREREG_SELECTIVE Part A dev run: XWC-M selective judge on the design dev split (TalkVid v2, MultiTalk v2,
# VoxBlink2 split A dev; never split B, never the design test split).
#   1. samples: dev clips from hpc_next/results_hpc/design_manifest_dev.csv; calib = md5("cal:" + speaker) even.
#      English train set = N_TRAIN MultiTalk fine-tune tracks ($WORK/course/mt/mt_en.csv), minus dev speakers.
#   2. per-window SyncNet v2 embeddings (research/swarm/decision_judge/embed.py), GPU if present.
#   3. research/fix/xwc_judge.py features (20 same-language donors, hard shifts +-8, +-12) and decide.
#SBATCH --job-name=xwc
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=slurm-%x-%j.log
set -euo pipefail
CODE=${HPCQ_CODE:-$(cd "$(dirname "$0")/.." && pwd)}
export WORK=${WORK:-/scratch/$USER/indicsync_v2}
VENV=${VENV:-$WORK/envs/indicsync2}; SN=${SYNCNET_DIR:-$WORK/software/syncnet_python}
RESULTS=${RESULTS:-${HPCQ_OUT:-$CODE/research/fix/results_xwc}}
T=$WORK/xwc; mkdir -p "$RESULTS" "$T"
export PATH=$WORK/bin:$PATH MPLCONFIGDIR=$WORK/cache/mpl XDG_CACHE_HOME=$WORK/cache
source "$VENV/bin/activate"
cd "$CODE"
V2=${TVMT_VERSIONS:-$WORK/design_versions_v2}; VB=${VB2_VERSIONS:-$WORK/design_versions}
for d in "$V2" "$VB" "$WORK/course/mt/crops"; do [ -d "$d" ] || { echo "missing $d"; exit 2; }; done
python - "$T" "$V2" "$VB" "$WORK/course/mt" "${N_TRAIN:-400}" <<'PY'
import hashlib, os, sys
import pandas as pd
T, V2, VB, MT, NT = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
d = pd.read_csv("hpc_next/results_hpc/design_manifest_dev.csv", dtype=str)
assert set(d.split) == {"dev"}, "dev manifest holds non-dev rows"
d["speaker"] = d.dataset + ":" + d.speaker_id
d["calib"] = [int(int(hashlib.md5(("cal:" + s).encode()).hexdigest(), 16) % 2 == 0) for s in d.speaker]
d["vdir"] = [VB if ds == "voxblink2" else V2 for ds in d.dataset]
ok = [os.path.exists(f"{v}/{u}/r100.mp4") and os.path.exists(f"{v}/{u}/r100.wav") for u, v in zip(d.uid, d.vdir)]
print("dev clips", len(d), "with r100 crops", sum(ok)); d = d[ok]
for v, g in d.groupby("vdir"):
    g[["uid", "lang", "speaker", "calib"]].to_csv(f"{T}/dev_{os.path.basename(v)}.csv", index=False)
d[["uid", "lang", "speaker", "calib", "dataset"]].to_csv(f"{T}/dev_all.csv", index=False)
os.makedirs(f"{T}/wav_dev", exist_ok=True)
for u, v in zip(d.uid, d.vdir):
    os.makedirs(f"{T}/wav_dev/{u}", exist_ok=True)
    l = f"{T}/wav_dev/{u}/r100.wav"
    os.path.lexists(l) or os.symlink(f"{v}/{u}/r100.wav", l)
m = pd.read_csv(f"{MT}/mt_en.csv", dtype=str)
mts = set(d[d.dataset == "multitalk"].speaker_id)
m = m[~m.speaker.isin(mts)]
m = m.drop_duplicates("speaker").head(NT)                     # one track per training speaker
m["lang"], m["calib"] = "en", 1
m[["uid", "lang", "speaker", "calib"]].to_csv(f"{T}/train.csv", index=False)
os.makedirs(f"{T}/wav_train", exist_ok=True)
for u in m.uid:
    os.makedirs(f"{T}/wav_train/{u}", exist_ok=True)
    l = f"{T}/wav_train/{u}/r100.wav"
    os.path.lexists(l) or os.symlink(f"{MT}/crops/{u}.wav", l)
print("train tracks", len(m), "speakers", m.speaker.nunique())
PY
E=research/swarm/decision_judge/embed.py
python $E --versions "$V2" --sample "$T/dev_$(basename "$V2").csv" --syncnet_dir "$SN" --out "$T/emb" --vers r100 | tail -2
python $E --versions "$VB" --sample "$T/dev_$(basename "$VB").csv" --syncnet_dir "$SN" --out "$T/emb" --vers r100 | tail -2
python $E --versions "$WORK/course/mt/crops" --flat 1 --sample "$T/train.csv" --syncnet_dir "$SN" --out "$T/emb" --vers r100 | tail -2
X=research/fix/xwc_judge.py
python $X features --emb "$T/emb" --sample "$T/dev_all.csv" --wav_dir "$T/wav_dev" --out "$T/feats_dev.csv" | tail -12
python $X features --emb "$T/emb" --sample "$T/train.csv" --wav_dir "$T/wav_train" --out "$T/feats_train.csv" | tail -4
python $X decide --feats "$T/feats_dev.csv" --train_feats "$T/feats_train.csv" --out "$RESULTS"
cp "$T"/dev_all.csv "$T"/train.csv "$RESULTS/"
