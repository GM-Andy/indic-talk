"""Per-clip nuisance covariates for the matched-gap control (CPU only).

For each clip of a table (uid, lang, dataset, cluster, path):
  width, height, fps, video_kbps, audio_kbps   from ffprobe
  snr_db        WADA-style SNR estimate (Kim and Stern 2008) of the 16 kHz mono audio
  face_w        median face width in pixels (MediaPipe FaceMesh landmarks 234-454), 13 frames
  face_frac     face_w / frame width
  yaw, pitch    median head-pose proxies: nose-tip offset from the cheek midpoint over face width,
                nose-tip offset from the eye-chin midline over face height
  face_found    share of sampled frames with a face
Usage: python clip_covariates.py --table T.csv --out OUT.csv [--shard i/k]. Resumable per clip.
"""
import argparse, csv, json, os, subprocess, sys

import cv2
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--table", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--shard", default="0/1")
A = ap.parse_args()
i, k = (int(x) for x in A.shard.split("/"))
T = pd.read_csv(A.table)
T = T.iloc[i::k]
done = set(pd.read_csv(A.out).uid) if os.path.exists(A.out) else set()
COLS = ["uid", "lang", "dataset", "cluster", "width", "height", "fps", "video_kbps", "audio_kbps", "snr_db",
        "face_w", "face_frac", "yaw", "pitch", "face_found", "error"]


def probe(p):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", p], capture_output=True, text=True)
    s = json.loads(r.stdout)["streams"]
    v = next(x for x in s if x["codec_type"] == "video")
    a = next((x for x in s if x["codec_type"] == "audio"), {})
    num, den = (float(x) for x in v.get("avg_frame_rate", "0/1").split("/"))
    kb = lambda x: float(x.get("bit_rate", "nan")) / 1000
    return dict(width=int(v["width"]), height=int(v["height"]), fps=num / den if den else np.nan,
                video_kbps=kb(v), audio_kbps=kb(a))


def wada_snr(x):
    """WADA-SNR: SNR from the Gamma-shape of the amplitude distribution (Kim and Stern 2008)."""
    x = x.astype(np.float64)
    x = x / (np.abs(x).max() + 1e-12)
    a = np.abs(x) + 1e-10
    g = np.log(a.mean()) - np.log(a).mean()
    db = np.arange(-20, 101)
    # G(SNR) tabulated by simulating Gamma(0.4) speech plus Gaussian noise (rises with SNR)
    gs = np.maximum.accumulate(np.array([_g(d) for d in db]))
    return float(np.interp(g, gs, db))


_GTAB = {}


def _g(d, n=20000, rng=np.random.default_rng(0)):
    if d not in _GTAB:
        s = rng.gamma(0.4, 1.0, n) * rng.choice([-1, 1], n)
        s /= s.std()
        z = rng.standard_normal(n) * 10 ** (-d / 20)
        a = np.abs(s + z) + 1e-10
        _GTAB[d] = np.log(a.mean()) - np.log(a).mean()
    return _GTAB[d]


def audio(p):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", p, "-ac", "1", "-ar", "16000", "-f", "s16le", "-"],
                       capture_output=True)
    return np.frombuffer(r.stdout, dtype=np.int16)


import mediapipe as mp  # noqa: E402
FM = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1)


def face(p):
    cap = cv2.VideoCapture(p)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 130
    ws, yaws, pitches, found = [], [], [], 0
    idx = np.linspace(0, n - 1, 13).astype(int)
    for j in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(j))
        ok, fr = cap.read()
        if not ok:
            continue
        res = FM.process(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        if not res.multi_face_landmarks:
            continue
        L = res.multi_face_landmarks[0].landmark
        P = np.array([[q.x * fr.shape[1], q.y * fr.shape[0]] for q in L])
        w = np.linalg.norm(P[234] - P[454]); h = np.linalg.norm(P[10] - P[152])
        if w < 1 or h < 1:
            continue
        found += 1
        ws.append(w)
        yaws.append((P[1, 0] - (P[234, 0] + P[454, 0]) / 2) / w)
        pitches.append((P[1, 1] - (P[10, 1] + P[152, 1]) / 2) / h)
    cap.release()
    med = lambda v: float(np.median(v)) if v else np.nan
    return dict(face_w=med(ws), yaw=med(yaws), pitch=med(pitches), face_found=found / len(idx))


new = not os.path.exists(A.out)
with open(A.out, "a", newline="") as fh:
    w = csv.DictWriter(fh, COLS)
    if new:
        w.writeheader()
    for n, r in enumerate(T.itertuples()):
        if r.uid in done:
            continue
        row = dict(uid=r.uid, lang=r.lang, dataset=r.dataset, cluster=r.cluster, error="")
        try:
            row.update(probe(r.path))
            row["snr_db"] = wada_snr(audio(r.path))
            row.update(face(r.path))
            row["face_frac"] = row["face_w"] / row["width"]
        except Exception as e:  # noqa: BLE001
            row["error"] = f"{type(e).__name__}: {e}"[:200]
        w.writerow(row); fh.flush()
        if n % 50 == 0:
            print(n, "/", len(T), flush=True)
print("done", flush=True)
