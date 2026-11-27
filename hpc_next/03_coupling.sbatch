#!/bin/bash
# CPU job: lip speed + opening + lip-voice coupling on every selected clip at its raw
# frame rate. This is the observational cross-section (HPC_AGENT_PROMPT Step 8 item 8,
# r = 1.0 raw) measured with MediaPipe, using the shared formulas in common.py.
# Appends to results/coupling_all.csv, so a killed job resumes.
# Submit: sbatch -p <CPU partition> 03_coupling.sbatch     (check the name with `sinfo`)
#SBATCH --job-name=indicsync_coupling
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%x-%j.log
export PATH="${FFMPEG_BIN:-/scratch/tanmay.mohan.ug24/indicsync_v2/bin}:$PATH"   # static ffmpeg lives here; compute nodes have none

# ---- check with `sinfo` and edit ----
CONDA_SH=${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}   # TODO: adjust if conda lives elsewhere
ENV_NAME=${ENV_NAME:-indicsync2}

REPO_DIR=${REPO_DIR:-${HPCQ_SCRIPT_DIR:-$(cd "$(dirname "$0")" && pwd)}}
export REPO_DIR CLIP_TABLE=${CLIP_TABLE:-$REPO_DIR/../team_per_clip.csv}
export CLIPS=${CLIPS:-/scratch/$USER/indicsync_v2/clips}
export RESULTS=${RESULTS:-$REPO_DIR/results}
mkdir -p "$RESULTS"
source "$CONDA_SH"
conda activate "$ENV_NAME"
export OMP_NUM_THREADS=1

python - <<'PY'
import os, sys, concurrent.futures as cf
import numpy as np, pandas as pd
sys.path.insert(0, os.environ["REPO_DIR"])
import common

LANGS = list(common.LANGS)
NPROC = int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))
OUT = common.res_path("coupling_all")
sel = common.select_clips()
done = set(pd.read_csv(OUT, on_bad_lines="skip").uid) if OUT.exists() else set()
todos = [u for u in sel.uid if u not in done]
print(f"selected: {len(sel)} | measured: {len(done & set(sel.uid))} | to do: {len(todos)}", flush=True)


def measure(uid):
    import cv2
    path = common.clips_dir() / f"{uid}.mp4"
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or common.FPS
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    if len(frames) < 20:
        return None
    env = common.wav_env(path, fps, len(frames))
    r = common.measure_series(common.mp_aperture(frames), env, fps)
    if r is None:
        return None
    return dict(uid=uid, frames=len(frames), fps_dl=fps, **r)


def safe(uid):
    try:
        return measure(uid)
    except Exception as e:
        print("measure failed:", uid, type(e).__name__, e, flush=True)
        return None


rows = []
with cf.ProcessPoolExecutor(NPROC) as ex:
    for i, r in enumerate(ex.map(safe, todos, chunksize=2), 1):
        if r:
            rows.append(r)
        if i % 200 == 0:      # checkpoint so a killed job resumes
            pd.DataFrame(rows).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
            rows = []
            print(f"{i}/{len(todos)} done", flush=True)
if rows:
    pd.DataFrame(rows).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
print("coupling_all rows:", len(pd.read_csv(OUT)), flush=True)
PY
