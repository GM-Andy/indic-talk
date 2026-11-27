"""Write mouth-motion gain versions of every sampled clip (prereg PREREG_INTERNALS.md, task I4).

For WORK/versions/<uid>/r100.mp4 (224 crop, 25 fps) writes GAIN_DIR/<uid>/g<100*alpha>.mp4 with
internals_lib.motion_gain (x' = L + alpha (x - L), L = 9-frame moving average, lower half of the
crop, 16 px feather) and links the untouched r100.wav as g<...>.wav. alpha = 1 is re-encoded with
the same settings (g100, the null for re-encoding). Audio and timing are never changed, so every
version is perfectly in sync; only the size of fast mouth motion changes.
Env: SAMPLE, VERSIONS_DIR, GAIN_DIR, GAINS (default 0,0.5,1,1.5), LIMIT, SHARD i/k.
"""
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import internals_lib as L  # noqa: E402

VDIR, GD = Path(os.environ["VERSIONS_DIR"]), Path(os.environ["GAIN_DIR"])
GAINS = [float(g) for g in os.environ.get("GAINS", "0,0.5,1,1.5").split(",") if g]
LIMIT = int(os.environ.get("LIMIT", "0")); si, sk = (int(x) for x in os.environ.get("SHARD", "0/1").split("/"))


def read(p):
    cap, fr = cv2.VideoCapture(str(p)), []
    while True:
        ok, x = cap.read()
        if not ok:
            break
        fr.append(x)
    return np.stack(fr)


def write(frames, dst):
    T, H, W, _ = frames.shape
    tmp = str(dst) + ".tmp.mp4"
    p = subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                        "-r", "25", "-i", "-", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", tmp],
                       input=np.ascontiguousarray(frames).tobytes(), timeout=600)
    if p.returncode:
        raise RuntimeError("ffmpeg failed")
    os.replace(tmp, dst)


s = pd.read_csv(os.environ["SAMPLE"], dtype={"uid": str})
if LIMIT:
    s = s.groupby("group").head(LIMIT)
n_ok = n_fail = 0
for r in s.iloc[si::sk].itertuples():
    src, wav = VDIR / r.uid / "r100.mp4", VDIR / r.uid / "r100.wav"
    if not (src.exists() and wav.exists()):
        continue
    od = GD / r.uid; od.mkdir(parents=True, exist_ok=True)
    try:
        fr = None
        for g in GAINS:
            tag = f"g{int(round(100 * g)):03d}"
            if (od / f"{tag}.mp4").exists():
                continue
            fr = read(src) if fr is None else fr
            write(L.motion_gain(fr, g) if g != 1 else fr, od / f"{tag}.mp4")
            if not (od / f"{tag}.wav").exists():
                os.symlink(wav, od / f"{tag}.wav")
        n_ok += 1
    except Exception as e:  # noqa: BLE001
        n_fail += 1; print("failed", r.uid, type(e).__name__, str(e)[:160], flush=True)
print(f"gain versions: ok {n_ok} failed {n_fail}", flush=True)
