#!/bin/bash
# GPU job, RTX 6000 only: Step 2 automatic talking check with TalkNet-ASD.
# Runs on every selected clip that has no human label (annotation blank), and on every
# MultiTalk clip (CLIP_SET=multitalk). Per clip: share of frames where the tracked face
# is the active speaker. Under 0.5 -> label_ai = not_talking and the clip is excluded by
# 05_analyse.py. Counts are printed and written to results/asd_log.txt.
# Estimate: ~1 s per clip -> ~20 min for 1,200 clips. Resumable by uid.
# Submit: sbatch -p <GPU partition> --gres=gpu:1 10_asd.sbatch
#SBATCH --job-name=indicsync_asd
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.log
export PATH="${FFMPEG_BIN:-/scratch/tanmay.mohan.ug24/indicsync_v2/bin}:$PATH"   # static ffmpeg lives here; compute nodes have none

CONDA_SH=${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}   # TODO: adjust if conda lives elsewhere
ENV_NAME=${ENV_NAME:-indicsync2}
REPO_DIR=${REPO_DIR:-${HPCQ_SCRIPT_DIR:-$(cd "$(dirname "$0")" && pwd)}}
export REPO_DIR
export CLIP_TABLE=${CLIP_TABLE:-$REPO_DIR/../team_per_clip.csv}
export WORK=${WORK:-/scratch/$USER/indicsync_v2}
export RESULTS=${RESULTS:-$REPO_DIR/results}
export TALKNET_DIR=${TALKNET_DIR:-$WORK/software/TalkNet-ASD}
mkdir -p "$RESULTS"
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1); echo "GPU: $GPU_NAME"
case "$GPU_NAME" in *H200*) [ "${ALLOW_H200:-0}" = 1 ] || { echo "Refusing H200 (set ALLOW_H200=1)." >&2; exit 1; } ;; esac
source "$CONDA_SH"; conda activate "$ENV_NAME"

python - <<'PY'
import math, os, sys
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.environ["REPO_DIR"])
sys.path.insert(0, os.environ["TALKNET_DIR"])
import common
import python_speech_features
from scipy.io import wavfile
from talkNet import talkNet          # authors' model definition, unmodified

OUT = common.res_path("asd")
CKPT = os.path.join(os.environ["TALKNET_DIR"], "pretrain_TalkSet.model")
if not os.path.exists(CKPT):
    sys.exit(f"TalkNet checkpoint missing: {CKPT} (run 02_env.sh)")
net = talkNet()
net.loadParameters(CKPT)
net.eval()
DURATIONS = [1, 1, 1, 2, 2, 2, 3, 3, 4, 5, 6]   # authors' demo averaging set


def active_share(crops, wav):
    """TalkNet score per frame on the already tracked crops; score >= 0 means talking.

    Crops come from the shared SyncNet track (224x224), so the face detector is not
    re-run. The authors' demo re-crops with 0.4 padding, so this share is approximate.
    """
    gray = np.stack([np.dot(f[..., :3], [0.114, 0.587, 0.299]) for f in np.asarray(crops)])
    video = gray[:, 56:168, 56:168]                      # centre 112 as in demoTalkNet.py
    _, audio = wavfile.read(str(wav))
    af = python_speech_features.mfcc(audio, 16000, numcep=13, winlen=0.025, winstep=0.010)
    n = min((af.shape[0] - af.shape[0] % 4) / 100.0, video.shape[0] / 25.0)
    af = af[:int(round(n * 100))]
    video = video[:int(round(n * 25))]
    if len(video) < 25 or len(af) < 100:
        return None
    allv = []
    for dur in DURATIONS:
        scores = []
        for i in range(int(math.ceil(n / dur))):
            a = torch.FloatTensor(af[i * dur * 100:(i + 1) * dur * 100]).unsqueeze(0).cuda()
            v = torch.FloatTensor(video[i * dur * 25:(i + 1) * dur * 25]).unsqueeze(0).cuda()
            with torch.no_grad():
                ea = net.model.forward_audio_frontend(a)
                ev = net.model.forward_visual_frontend(v)
                ea, ev = net.model.forward_cross_attention(ea, ev)
                out = net.model.forward_audio_visual_backend(ea, ev)
                scores.extend(net.lossAV.forward(out, labels=None))
        allv.append(scores)
    s = np.round(np.mean(np.array(allv), axis=0), 1).astype(float)
    return float(np.mean(s >= 0)), len(s)


sel = common.select_clips()
if os.environ.get("CLIP_SET", "main") == "multitalk":
    todo = sel                                     # all MultiTalk clips need a label
else:
    todo = sel[sel.annotation.isna()]              # T clips keep the human label
done = set(pd.read_csv(OUT, on_bad_lines="skip").uid) if OUT.exists() else set()
todo = [r for r in todo.itertuples() if r.uid not in done]
print(f"clips needing an AI label: {len(todo)} of {len(sel)}", flush=True)

rows = []
for n, r in enumerate(todo, 1):
    pre = common.work_dir() / "preprocessed"
    try:
        crops = np.load(pre / f"{r.uid}.npy")
        share, nf = active_share(crops, pre / f"{r.uid}.wav")
        if share is None:
            raise ValueError("clip too short")
        rows.append(dict(uid=r.uid, language=r.group, active_share=share, frames=nf,
                         label_ai="talking" if share >= 0.5 else "not_talking", error=""))
    except Exception as e:
        rows.append(dict(uid=r.uid, language=r.group, active_share=np.nan, frames=0,
                         label_ai="unknown", error=f"{type(e).__name__}: {e}"[:120]))
    if n % 200 == 0:
        pd.DataFrame(rows).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
        rows = []
        print(f"[checkpoint] {n}/{len(todo)}", flush=True)
if rows:
    pd.DataFrame(rows).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
if not OUT.exists():
    pd.DataFrame(columns=["uid", "language", "active_share", "frames", "label_ai", "error"]).to_csv(OUT, index=False)

d = pd.read_csv(OUT, on_bad_lines="skip")
counts = d.groupby(["language", "label_ai"]).size().unstack(fill_value=0)
log = ["# TalkNet-ASD automatic talking check (AI labels, humans re-check later)", "",
       f"clips labelled: {len(d)}", "", counts.to_string(), "",
       f"below 0.5 (excluded from the study): {(d.label_ai == 'not_talking').sum()}"]
(common.results_dir() / "asd_log.txt").write_text("\n".join(log) + "\n")
print("\n".join(log), flush=True)
PY
