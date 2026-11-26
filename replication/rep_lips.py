"""MediaPipe lip measures per MultiTalk clip (PREREG_REPLICATION.md R6), CPU.

Usage: MP_TASK=face_landmarker.task python rep_lips.py CLIP_DIR SAMPLE_CSV OUT_CSV [N_PROC]
Uses hpc_next/common.py definitions (aperture = inner-lip gap / mouth width, lip speed =
mean |d aperture| * fps, 2-7 Hz voice coupling) on the first 5.2 s of each 512 clip.
"""
import csv, os, sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hpc_next"))
import common  # noqa: E402
import cv2  # noqa: E402
import pandas as pd  # noqa: E402

CL, S, OUT = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
NP = int(sys.argv[4]) if len(sys.argv) > 4 else 4


def one(uid):
    p = CL / f"{uid}.mp4"
    cap, fr = cv2.VideoCapture(str(p)), []
    while len(fr) < 130:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(f)
    cap.release()
    try:
        env = common.wav_env(p, 25.0, len(fr))
        m = common.measure_series(common.mp_aperture(fr), env, 25.0)
        return [uid] + ([m[k] for k in ("face_rate", "lip_speed", "opening_size", "coupling", "coupling_lag")] if m else [""] * 5)
    except Exception as e:
        return [uid, "", "", "", "", "", ]


if __name__ == "__main__":
    uids = [u for u in pd.read_csv(S).uid if (CL / f"{u}.mp4").exists()]
    done = set(pd.read_csv(OUT).uid) if OUT.exists() else set()
    todo = [u for u in uids if u not in done]
    with open(OUT, "a", newline="") as f, Pool(NP) as pool:
        w = csv.writer(f)
        if not done:
            w.writerow(["uid", "face_rate_mp", "lip_speed_mp", "opening_mp", "coupling_mp", "coupling_lag"])
        for i, row in enumerate(pool.imap_unordered(one, todo), 1):
            w.writerow(row); f.flush()
            if i % 100 == 0:
                print(i, "/", len(todo), flush=True)
