#!/bin/bash
# GPU job, RTX 6000 only: detect + track the face ONCE per clip and save the 224x224
# crops (uint8 npy), a 16 kHz mono wav and a small meta json. Every intervention
# (07) and every judge (08) reads these, so face detection never runs again.
# Resumable: a clip with both .npy and .wav is skipped.
# Estimate: 5 to 10 s per clip on one RTX 6000 -> ~3 h for 1,300 clips.
# Submit: sbatch -p <GPU partition> --gres=gpu:1 06_preprocess.sbatch
#SBATCH --job-name=indicsync_pre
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
export CLIPS=${CLIPS:-$WORK/clips}
export RESULTS=${RESULTS:-$REPO_DIR/results}
export PRE=$WORK/preprocessed
mkdir -p "$RESULTS" "$PRE"
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1); echo "GPU: $GPU_NAME"
case "$GPU_NAME" in *H200*) [ "${ALLOW_H200:-0}" = 1 ] || { echo "Refusing H200 (set ALLOW_H200=1)." >&2; exit 1; } ;; esac
source "$CONDA_SH"; conda activate "$ENV_NAME"

# The indic-talk repo already has a faithful syncnet_python port (S3FD, IoU tracking,
# 224 crop). Point TRACKER_PY at the file in that repo that exposes track_and_crop.
# Do not write a new detector here.
export TRACKER_PY=${TRACKER_PY:-}

python - <<'PY'
import importlib.util, json, os, subprocess, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.environ["REPO_DIR"])
import common

PRE, RESULTS = common.work_dir() / "preprocessed", common.results_dir()
OUT = common.res_path("preprocess")
sel = common.select_clips()


def load_tracker():
    """TODO(hpc): the repo's SyncNet port. Set TRACKER_PY to that file.

    It must expose: track_and_crop(path) -> (crops uint8 [T,224,224,3], fps float)
    or (crops, fps, face_rate), where face_rate is the share of source frames with a
    tracked face. Look under GM-Andy/indic-talk: scripts/ and slurm/ (the prompt says
    the port is there and matches official syncnet_python to 0.3%). Pass its path in
    TRACKER_PY.
    """
    p = os.environ.get("TRACKER_PY", "")
    if not p or not os.path.exists(p):
        sys.exit("TRACKER_PY is not set or does not exist.\n"
                 "Set it to the indic-talk file that exposes track_and_crop(path) -> "
                 "(crops uint8 [T,224,224,3], fps). This script does not implement a "
                 "second face detector on purpose.")
    spec = importlib.util.spec_from_file_location("repo_tracker", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "track_and_crop"):
        sys.exit(f"{p} has no track_and_crop(path) function")
    return mod.track_and_crop


def bitrate(path):
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                              "-show_entries", "stream=bit_rate", "-of", "csv=p=0", str(path)],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        return float(out) if out and out != "N/A" else np.nan
    except Exception:
        return np.nan


track_and_crop = load_tracker()
prev = pd.read_csv(OUT, on_bad_lines="skip") if OUT.exists() else pd.DataFrame(columns=["uid"])
frames = pd.to_numeric(prev["frames"], errors="coerce") if "frames" in prev else pd.Series(dtype=float)
done = set(prev.loc[frames > 0, "uid"]) if "uid" in prev else set()
todos = [r for r in sel.itertuples() if r.uid not in done]
print(f"selected: {len(sel)} | done: {len(done & set(sel.uid))} | to do: {len(todos)}", flush=True)

rows = []
for n, r in enumerate(todos, 1):
    npy, wav = PRE / f"{r.uid}.npy", PRE / f"{r.uid}.wav"
    src = common.clips_dir() / f"{r.uid}.mp4"
    if npy.exists() and wav.exists():
        continue
    try:
        got = track_and_crop(str(src))
        crops, fps = got[0], got[1]
        face_rate = float(got[2]) if len(got) > 2 else 1.0   # 1.0: tracker returned a full track
        crops = np.asarray(crops)
        if crops.ndim != 4 or crops.shape[-1] != 3 or len(crops) < 20:
            raise ValueError(f"bad crops shape {crops.shape}")
        np.save(npy, crops.astype(np.uint8))
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(src), "-ac", "1",
                        "-ar", "16000", str(wav)], check=True)
        meta = dict(uid=r.uid, fps=float(fps), frames=int(len(crops)),
                    face_rate=face_rate, bitrate=bitrate(src), src=str(src))
        with open(PRE / f"{r.uid}.json", "w") as f:
            json.dump(meta, f)
        rows.append(meta)
    except Exception as e:
        rows.append(dict(uid=r.uid, fps=np.nan, frames=0, face_rate=np.nan,
                         bitrate=bitrate(src), error=f"{type(e).__name__}: {e}"[:120]))
    if n % 50 == 0:
        pd.DataFrame(rows).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
        rows = []
        print(f"[checkpoint] {n}/{len(todos)}", flush=True)
if rows:
    pd.DataFrame(rows).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
print("preprocess rows:", len(pd.read_csv(OUT)), flush=True)
PY
